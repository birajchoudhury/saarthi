"""The transcript: the ledger of a conversation (D05).

Every message (your input, each model reply, each tool result) becomes one TranscriptEntry,
appended as it happens and never changed. Entries are numbered 1, 2, 3 … (`seq`) with no gaps.
The messages sent to the model are a *view* of the entries (`context_messages`), not the
entries themselves.

    store = JsonlStore("conversations")          # or MemoryStore() in tests
    store.append(entry, expected_seq=1)           # refused if someone else wrote seq 1 already
    entries = store.load(conversation_id)
"""

import fcntl
import json
import os
import re
import secrets
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

EntryKind = Literal["user_input", "model_message", "tool_result"]

# Replies that ended normally. Anything else (cut off, blocked, unknown) stays in the ledger
# but is left out of what the model sees next: a half sentence would mislead it, and a cut-off
# reply's tool calls have no results, which would break the validator's rules.
COMPLETE_REPLIES = ("stop", "tool_calls")

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # conversation IDs become file names


def new_conversation_id():
    return "c-" + secrets.token_hex(6)


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class TranscriptEntry:
    conversation_id: str
    seq: int                      # the ledger line number: 1, 2, 3 … no gaps
    kind: EntryKind
    message: dict                 # one OpenAI-compatible message, never modified (ADR-014)
    run_id: str | None = None     # the trace ID of the run that wrote it
    epoch: int = 1                # which view it belongs to (compaction comes later)
    provider: str | None = None
    model: str | None = None
    finish_reason: str | None = None   # model messages only: exactly what the provider sent
    in_context: bool = True            # shown to the model again? False for replies that weren't used
    entry_id: str = ""
    created_at: str = ""

    def to_json(self):
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, line):
        return cls(**json.loads(line))


def make_entry(conversation_id, seq, kind, message, **meta):
    return TranscriptEntry(conversation_id=conversation_id, seq=seq, kind=kind, message=message,
                           entry_id=secrets.token_hex(8), created_at=now_iso(), **meta)


def context_messages(entries):
    """The view sent to the model: every message, except model replies that weren't used, whether
    marked so explicitly (in_context=False) or, in entries saved before that field existed,
    because they didn't end normally."""
    return [e.message for e in entries
            if not (e.kind == "model_message" and (not e.in_context or e.finish_reason not in COMPLETE_REPLIES))]


# ---------------------------------------------------------------- stores

class SeqConflict(Exception):
    """append() was told to write a seq that isn't next: someone else wrote in between."""


class CorruptTranscript(Exception):
    """A stored conversation can't be read back (for example, a line cut off by a crash)."""


class ConversationStore:
    """The interface every store implements (D05 §3.11); tests/test_transcript_store.py is its
    conformance suite. Append-only: there is no update and no delete."""

    def append(self, entry, expected_seq):
        raise NotImplementedError

    def load(self, conversation_id, epoch=1):
        raise NotImplementedError


def _check_id(conversation_id):
    if not isinstance(conversation_id, str) or not _SAFE_ID.fullmatch(conversation_id):  # fullmatch: no "abc\n"
        raise ValueError(f"invalid conversation id {conversation_id!r}")


def _check_seq(entry, expected_seq, last_seq):
    if expected_seq != last_seq + 1:
        raise SeqConflict(f"conversation {entry.conversation_id}: expected to write seq "
                          f"{expected_seq}, but the last stored seq is {last_seq}")
    if entry.seq != expected_seq:
        raise ValueError(f"entry has seq {entry.seq} but expected_seq is {expected_seq}")


class MemoryStore(ConversationStore):
    """Keeps conversations in memory: for tests, and for runs without a conversation."""

    def __init__(self):
        self._conversations = {}

    def append(self, entry, expected_seq):
        _check_id(entry.conversation_id)
        entries = self._conversations.setdefault(entry.conversation_id, [])
        _check_seq(entry, expected_seq, entries[-1].seq if entries else 0)
        entries.append(entry)
        return entry

    def load(self, conversation_id, epoch=1):
        _check_id(conversation_id)
        return [e for e in self._conversations.get(conversation_id, []) if e.epoch == epoch]


def _last_line(f, chunk=4096):
    """The last non-empty line of a binary file (as bytes), read backwards from the end in chunks,
    so finding it costs the same however long the conversation is. None for an empty file."""
    f.seek(0, os.SEEK_END)
    position, tail = f.tell(), b""
    while position > 0:
        step = min(chunk, position)
        position -= step
        f.seek(position)
        tail = f.read(step) + tail
        stripped = tail.rstrip(b"\n")
        if b"\n" in stripped or position == 0:
            return stripped.rsplit(b"\n", 1)[-1] if stripped else None
    return None


class JsonlStore(ConversationStore):
    """One file per conversation, conversations/<id>.jsonl, one entry per line.

    Each append takes an exclusive lock, checks the last seq, writes one line and flushes it to
    disk (fsync) before returning, so a crash can lose at most the line being written. Each load
    takes a shared lock, so it never sees a line that a concurrent append is still writing.
    """

    def __init__(self, directory):
        self.directory = Path(directory)

    def path(self, conversation_id):
        _check_id(conversation_id)
        return self.directory / f"{conversation_id}.jsonl"

    def append(self, entry, expected_seq):
        path = self.path(entry.conversation_id)
        self.directory.mkdir(parents=True, exist_ok=True)
        with open(path, "a+b") as f:                 # binary, so we can seek to any byte
            fcntl.flock(f, fcntl.LOCK_EX)              # one writer at a time, across processes
            try:
                last = _last_line(f)
                try:
                    last_seq = TranscriptEntry.from_json(last.decode("utf-8")).seq if last else 0
                except (ValueError, TypeError) as e:     # bad JSON or bytes cut mid-character
                    raise CorruptTranscript(f"{path.name}: the last line can't be read: {e}") from None
                _check_seq(entry, expected_seq, last_seq)
                f.seek(0, os.SEEK_END)
                f.write((entry.to_json() + "\n").encode("utf-8"))
                f.flush()
                os.fsync(f.fileno())
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
        return entry

    def load(self, conversation_id, epoch=1):
        path = self.path(conversation_id)
        if not path.exists():
            return []
        with open(path, "rb") as f:
            fcntl.flock(f, fcntl.LOCK_SH)      # shared: many readers at once, but never during a write
            try:
                data = f.read()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
        # Parsed after the lock is released: a whole line that still can't be read was damaged
        # on disk (e.g. cut off by a crash), never caught half-written by a concurrent append.
        # Split on b"\n" only: str.splitlines() would also split on characters such as U+2028,
        # which may appear (unescaped) inside a message's text. Each line is decoded on its own,
        # inside the try, so bytes cut off in the middle of a character count as damage too.
        entries = []
        for number, raw in enumerate(data.split(b"\n"), start=1):
            if not raw.strip():
                continue
            try:
                entries.append(TranscriptEntry.from_json(raw.decode("utf-8")))
            except (ValueError, TypeError) as e:          # bad JSON, bad UTF-8, or wrong fields
                raise CorruptTranscript(f"{path.name} line {number} can't be read: {e}") from None
        return [e for e in entries if e.epoch == epoch]
