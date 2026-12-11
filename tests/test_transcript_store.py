"""The ConversationStore conformance suite (D05 §3.11): every store must pass the same tests."""

import tempfile
import unittest
from pathlib import Path

from saarthi.core.transcript import (CorruptTranscript, JsonlStore, MemoryStore, SeqConflict,
                                     context_messages, make_entry)


def entry(seq, text="hi", conversation="c-1", kind="user_input", **meta):
    role = {"user_input": "user", "model_message": "assistant", "tool_result": "tool"}[kind]
    return make_entry(conversation, seq, kind, {"role": role, "content": text}, **meta)


class StoreConformance:
    """Mixed into one TestCase per store; make_store() returns a fresh, empty store."""

    def make_store(self):
        raise NotImplementedError

    def setUp(self):
        self.store = self.make_store()

    def test_unknown_conversation_is_empty(self):
        self.assertEqual(self.store.load("c-nobody"), [])

    def test_load_returns_exactly_what_was_appended_in_order(self):
        written = [self.store.append(entry(i, f"m{i}"), expected_seq=i) for i in (1, 2, 3)]
        self.assertEqual(self.store.load("c-1"), written)

    def test_a_stale_expected_seq_is_refused(self):
        self.store.append(entry(1), expected_seq=1)
        with self.assertRaises(SeqConflict):
            self.store.append(entry(1, "the other writer"), expected_seq=1)   # someone wrote 1 already
        self.assertEqual([e.message["content"] for e in self.store.load("c-1")], ["hi"])

    def test_skipping_ahead_is_refused(self):
        with self.assertRaises(SeqConflict):
            self.store.append(entry(2), expected_seq=2)                       # nothing at 1 yet
        self.assertEqual(self.store.load("c-1"), [])

    def test_conversations_never_mix(self):
        self.store.append(entry(1, "mine", conversation="c-a"), expected_seq=1)
        self.store.append(entry(1, "yours", conversation="c-b"), expected_seq=1)
        self.assertEqual([e.message["content"] for e in self.store.load("c-a")], ["mine"])
        self.assertEqual([e.message["content"] for e in self.store.load("c-b")], ["yours"])

    def test_unsafe_conversation_ids_are_rejected(self):
        for bad in ("../etc/passwd", "a/b", "", "x" * 65, "abc\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.store.load(bad)

    def test_text_with_unusual_line_breaks_survives_a_round_trip(self):
        # pasted web text often contains these; only "\n" may end a stored line
        text = "a\u2028line\u2029paragraph\u0085next\rreturn"
        self.store.append(entry(1, text), expected_seq=1)
        self.store.append(entry(2, "after"), expected_seq=2)
        self.assertEqual([e.message["content"] for e in self.store.load("c-1")], [text, "after"])

    def test_there_is_no_way_to_change_or_delete(self):
        self.assertFalse(any(hasattr(self.store, name) for name in ("update", "delete", "remove", "replace")))


class TestMemoryStore(StoreConformance, unittest.TestCase):
    def make_store(self):
        return MemoryStore()


class TestJsonlStore(StoreConformance, unittest.TestCase):
    def make_store(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        return JsonlStore(self.dir.name)

    def test_a_conversation_survives_a_new_store_object(self):   # i.e. a restart
        self.store.append(entry(1, "remember me"), expected_seq=1)
        again = JsonlStore(self.dir.name)
        self.assertEqual(again.load("c-1")[0].message["content"], "remember me")

    def test_one_line_per_entry(self):
        for i in (1, 2):
            self.store.append(entry(i), expected_seq=i)
        self.assertEqual(len(Path(self.store.path("c-1")).read_text().splitlines()), 2)

    def test_append_finds_the_last_seq_from_the_end_of_a_long_file(self):
        for i in range(1, 201):
            self.store.append(entry(i, "x" * 50), expected_seq=i)   # lines span many read chunks
        with self.assertRaises(SeqConflict):
            self.store.append(entry(200), expected_seq=200)
        self.assertEqual(self.store.append(entry(201), expected_seq=201).seq, 201)

    def test_last_line_reads_across_chunk_boundaries(self):
        from saarthi.core.transcript import _last_line
        path = Path(self.dir.name) / "lines.bin"
        for content, expected in [(b"", None), (b"one\n", b"one"), (b"one\ntwo\n", b"two"),
                                  (b"a long first line\nlast\n\n", b"last"), (b"no newline at end", b"no newline at end")]:
            path.write_bytes(content)
            with open(path, "rb") as f:
                with self.subTest(content=content):
                    self.assertEqual(_last_line(f, chunk=4), expected)

    def test_a_load_waits_for_a_write_in_progress_instead_of_reading_half_a_line(self):
        import fcntl, threading, time
        self.store.append(entry(1), expected_seq=1)
        line = (entry(2).to_json() + "\n").encode("utf-8")
        result = {}

        def load():
            try:
                result["seqs"] = [e.seq for e in JsonlStore(self.dir.name).load("c-1")]
            except Exception as e:                       # without the shared lock: CorruptTranscript
                result["error"] = f"{type(e).__name__}: {e}"

        with open(self.store.path("c-1"), "ab") as f:    # act as a writer that is part-way through a line
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(line[:25])
            f.flush()
            reader = threading.Thread(target=load)
            reader.start()
            time.sleep(0.3)
            self.assertTrue(reader.is_alive(), f"load didn't wait for the writer: {result}")
            f.write(line[25:])
            f.flush()
            fcntl.flock(f, fcntl.LOCK_UN)
        reader.join(timeout=5)
        self.assertEqual(result, {"seqs": [1, 2]})

    def test_a_line_cut_off_in_the_middle_of_a_character_is_reported_as_corrupt(self):
        self.store.append(entry(1), expected_seq=1)
        line = (entry(2, "नमस्ते").to_json() + "\n").encode("utf-8")
        cut = line.index("नमस्ते".encode("utf-8")) + 1          # one byte into a 3-byte character
        with open(self.store.path("c-1"), "ab") as f:
            f.write(line[:cut])                                  # the crash
        with self.assertRaises(CorruptTranscript):
            self.store.load("c-1")

    def test_a_line_cut_off_by_a_crash_is_reported_not_skipped(self):
        self.store.append(entry(1), expected_seq=1)
        with open(self.store.path("c-1"), "a") as f:
            f.write('{"conversation_id": "c-1", "seq": 2, "ki')          # the crash
        with self.assertRaises(CorruptTranscript):
            self.store.load("c-1")


class TestOlderSavedConversations(unittest.TestCase):
    def test_entries_saved_before_in_context_existed_still_load_and_show_as_before(self):
        import json
        from saarthi.core.transcript import TranscriptEntry
        old_line = json.dumps({"conversation_id": "c-1", "seq": 1, "kind": "model_message",
                               "message": {"role": "assistant", "content": "hi"}, "run_id": None, "epoch": 1,
                               "provider": None, "model": None, "finish_reason": "stop", "entry_id": "e", "created_at": ""})
        entry = TranscriptEntry.from_json(old_line)                     # no in_context field at all
        self.assertTrue(entry.in_context)
        self.assertEqual(context_messages([entry]), [{"role": "assistant", "content": "hi"}])

    def test_a_reply_marked_not_in_context_is_left_out(self):
        hidden = entry(2, "", kind="model_message", finish_reason="stop", in_context=False)
        self.assertEqual(context_messages([entry(1, "q"), hidden]), [{"role": "user", "content": "q"}])


class TestContextView(unittest.TestCase):
    def test_replies_that_did_not_end_normally_stay_in_the_ledger_but_not_in_the_view(self):
        entries = [entry(1, "plan my trip"),
                   entry(2, "Day one: arrive at", kind="model_message", finish_reason="length"),
                   entry(3, "and the hotel?"),
                   entry(4, "The hotel is…", kind="model_message", finish_reason="stop")]
        self.assertEqual([m["content"] for m in context_messages(entries)],
                         ["plan my trip", "and the hotel?", "The hotel is…"])


if __name__ == "__main__":
    unittest.main()
