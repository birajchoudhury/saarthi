"""How a run ended. Every run returns exactly one Outcome; nothing escapes as a crash."""

from dataclasses import dataclass
from typing import Literal, get_args

# Four ways to end so far; `suspended` (waiting for approval) and `cancelled` come later.
Kind = Literal["completed", "budget_exhausted", "refused", "failed"]
KINDS = frozenset(get_args(Kind))


@dataclass(frozen=True)
class Outcome:
    kind: Kind
    text: str | None = None      # the answer, or the partial reply when it didn't complete
    reason: str | None = None    # why it didn't complete: "truncated", "max_turns", "content_filter", an error
    turns: int = 0               # model calls made
    trace_id: str | None = None  # where to look: traces/<trace_id>.jsonl

    def __post_init__(self):
        # A type hint is only a hint; this makes an unknown kind impossible at runtime.
        if self.kind not in KINDS:
            raise ValueError(f"unknown outcome kind {self.kind!r}; expected one of {sorted(KINDS)}")

    @property
    def completed(self):
        return self.kind == "completed"
