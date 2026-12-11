"""Trace assertions: each guarantee, checked against the spans of a finished run (ADR-017).

They read only the trace, in OpenTelemetry's standard names, never the loop's code. So they
catch a broken guarantee whatever broke it, and the standard ones also run on traces from
other agents and frameworks (for the scorecard, ADR-016).

    python -m saarthi.core.assertions traces/            # check every trace
    python -m saarthi.core.assertions traces/<id>.jsonl
"""

import sys
from pathlib import Path

from saarthi.core.otlp import STATUS_ERROR, load_trace
from saarthi.core.outcome import KINDS

OP = "gen_ai.operation.name"


def _op(spans, name):
    return [s for s in spans if s["attrs"].get(OP) == name]


def exactly_one_outcome(spans):
    """Guaranteed exit: every run ends with exactly one known outcome. (Saarthi's own guarantee.)"""
    roots = [s for s in _op(spans, "invoke_agent") if s["parent_id"] is None]
    if len(roots) != 1:
        return [f"expected exactly one root invoke_agent span, found {len(roots)}"]
    kind = roots[0]["attrs"].get("saarthi.outcome.kind")
    if kind not in KINDS:
        return [f"the run ended without a known outcome (saarthi.outcome.kind={kind!r})"]
    return []


def _requesting_chat(tool, chats):
    """The chat span whose reply asked for this tool: our span link if present; otherwise
    (traces from other agents) the latest chat span in the same trace that ended before it."""
    by_id = {c["span_id"]: c for c in chats}
    for link in tool["links"]:
        if link["span_id"] in by_id:
            return by_id[link["span_id"]]
    earlier = [c for c in chats if c["trace_id"] == tool["trace_id"] and c["end_ns"] <= tool["start_ns"]]
    return max(earlier, key=lambda c: c["end_ns"], default=None)


def no_tool_from_truncated_reply(spans):
    """Never run a cut-off tool call: no execute_tool span requested by a chat reply that
    stopped on the token limit. (A standard check: it uses only standard names.)"""
    chats = _op(spans, "chat")
    problems = []
    for tool in _op(spans, "execute_tool"):
        name = tool["attrs"].get("gen_ai.tool.name")
        chat = _requesting_chat(tool, chats)
        if chat is None:
            problems.append(f"tool {name!r} ran with no chat span that requested it")
        elif "length" in (chat["attrs"].get("gen_ai.response.finish_reasons") or []):
            problems.append(f"tool {name!r} ran from a reply cut off by the token limit")
    return problems


def every_chat_was_validated(spans):
    """The history is checked before every model call: for each chat span, the last
    validate_transcript span before it in the same run passed. (Saarthi's own guarantee.)"""
    validations = [s for s in spans if s["name"] == "validate_transcript"]
    problems = []
    for chat in sorted(_op(spans, "chat"), key=lambda s: s["start_ns"]):
        before = [v for v in validations
                  if v["parent_id"] == chat["parent_id"] and v["end_ns"] <= chat["start_ns"]]
        last = max(before, key=lambda v: v["end_ns"], default=None)
        turn = chat["attrs"].get("saarthi.turn")
        if last is None:
            problems.append(f"model call (turn {turn}) was made without validating the history")
        elif last["status_code"] == STATUS_ERROR:
            problems.append(f"model call (turn {turn}) was made after the history failed validation")
    return problems


def _incomplete(chat):
    """A model call whose reply never finished: our own flag, or, in other agents' traces, a chat
    span that failed without any finish reason (OpenTelemetry's way of saying the same)."""
    attrs = chat["attrs"]
    if "saarthi.stream.complete" in attrs:
        return attrs["saarthi.stream.complete"] is False
    return chat["status_code"] == STATUS_ERROR and not attrs.get("gen_ai.response.finish_reasons")


def no_tool_from_incomplete_stream(spans):
    """Never act on a reply that didn't finish: no execute_tool span was requested by a chat span
    whose stream broke off or ended without a finish reason."""
    chats = _op(spans, "chat")
    problems = []
    for tool in _op(spans, "execute_tool"):
        chat = _requesting_chat(tool, chats)
        if chat is not None and _incomplete(chat):
            problems.append(f"tool {tool['attrs'].get('gen_ai.tool.name')!r} ran from a reply whose stream never finished")
    return problems


ASSERTIONS = (exactly_one_outcome, no_tool_from_truncated_reply, every_chat_was_validated,
              no_tool_from_incomplete_stream)


def check_trace(spans):
    """All violations in one trace; an empty list means every guarantee held."""
    return [problem for assertion in ASSERTIONS for problem in assertion(spans)]


def main(paths):
    files = []
    for p in map(Path, paths or ["traces"]):
        files += sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    failed = 0
    for f in files:
        problems = check_trace(load_trace(f))
        failed += bool(problems)
        print(("FAIL " if problems else "PASS ") + f.name)
        for problem in problems:
            print("   ", problem)
    print(f"{len(files) - failed}/{len(files)} traces passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
