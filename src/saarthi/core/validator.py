"""The validator: rules checked on the history before every model call (D05 §3.5).

Each rule is a small, pure function that returns a list of problems (empty = the rule holds),
the same shape as the trace assertions. The numbers are D05's.

    problems = validate(messages, entries)      # [] or [Violation(rule, problem), ...]

Rules 4-6 (thinking blocks, byte-identical epochs) arrive with thinking and compaction.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Violation:
    rule: str
    problem: str

    def __str__(self):
        return f"{self.rule}: {self.problem}"


def _tool_calls(message):
    """The tool calls of a message that are at least objects; malformed ones are reported by rule 7."""
    calls = message.get("tool_calls") or []
    return [c for c in calls if isinstance(c, dict)] if isinstance(calls, list) else []


def _id(value):
    """An ID is non-empty text; anything else counts as missing (rule 7 reports it). This keeps
    strange values (lists, dictionaries) out of the sets and dictionaries the other rules build."""
    return value if isinstance(value, str) and value else None


def _calls(message):
    return [_id(c.get("id")) for c in _tool_calls(message)]


def _function(call):
    """A tool call's function object, or {} if it's missing or isn't an object (never raises)."""
    function = call.get("function")
    return function if isinstance(function, dict) else {}


def _names(message):
    return {_id(c.get("id")): _function(c).get("name") for c in _tool_calls(message)}


def _tool_call_problems(n, k, call):
    """Every field the OpenAI-compatible format requires of one tool call, checked one by one."""
    if not isinstance(call, dict):
        return [f"message {n}: tool call {k} isn't an object"]
    call_id = call.get("id")
    label = call_id if isinstance(call_id, str) and call_id else k
    problems = []
    if not isinstance(call_id, str) or not call_id:
        problems.append(f"message {n}: tool call {k} has no id")
    if call.get("type") != "function":
        problems.append(f"message {n}: tool call {label} has type {call.get('type')!r}, not 'function'")
    function = call.get("function")
    if not isinstance(function, dict):
        problems.append(f"message {n}: tool call {label} has no function object")
        return problems
    if not isinstance(function.get("name"), str) or not function.get("name"):
        problems.append(f"message {n}: tool call {label} has no function name")
    if not isinstance(function.get("arguments"), str):
        problems.append(f"message {n}: tool call {label} has no arguments text")
    return problems


def _tool_block_after(messages, i):
    """The tool messages directly after messages[i] (stops at the first non-tool message)."""
    block = []
    for m in messages[i + 1:]:
        if m.get("role") != "tool":
            break
        block.append(m)
    return block


def _replies_with_calls(messages):
    """Each assistant reply that made tool calls: (its index, the reply, the messages after it up to
    the next assistant reply). A result belongs to the reply just before it, so IDs only need to be
    unique within one reply and its results; some servers number calls per reply (call_0, call_1)."""
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and _tool_calls(m):
            end = next((j for j in range(i + 1, len(messages)) if messages[j].get("role") == "assistant"),
                       len(messages))
            yield i, m, messages[i + 1:end]


def _results(segment):
    return [t for t in segment if t.get("role") == "tool"]


def rule_1_calls_match_results(messages):
    """Every tool call has a result before the next assistant reply, and every tool result answers
    a call made by the assistant reply just before it."""
    problems = []
    for _, reply, after in _replies_with_calls(messages):
        answered = {_id(t.get("tool_call_id")) for t in _results(after)}
        for call_id, name in _names(reply).items():
            if call_id not in answered:
                problems.append(f"call {call_id} ({name}) has no result")
    calls_of_last_reply = set()
    for m in messages:
        if m.get("role") == "assistant":
            calls_of_last_reply = set(_calls(m))
        elif m.get("role") == "tool" and _id(m.get("tool_call_id")) not in calls_of_last_reply:
            problems.append(f"tool result for {m.get('tool_call_id')} answers no call")
    return problems


def rule_2_each_result_once(messages):
    """Within one reply, each call ID appears once, and each call has at most one result."""
    problems = []
    for _, reply, after in _replies_with_calls(messages):
        ids = _calls(reply)
        for dup in sorted({x for x in ids if x is not None and ids.count(x) > 1}):
            problems.append(f"call {dup} appears twice in one reply")
        seen = set()
        for t in _results(after):
            call_id = _id(t.get("tool_call_id"))
            if call_id in seen:
                problems.append(f"call {call_id} has more than one result")
            seen.add(call_id)
    return problems


def rule_3_batch_whole(messages):
    """All results of one reply sit together, directly after it."""
    problems = []
    for i, reply, after in _replies_with_calls(messages):
        block = _tool_block_after(messages, i)
        in_block = {_id(t.get("tool_call_id")) for t in block}
        elsewhere = {_id(t.get("tool_call_id")) for t in _results(after[len(block):])}
        for call_id, name in _names(reply).items():
            if call_id not in in_block and call_id in elsewhere:
                problems.append(f"the result of call {call_id} ({name}) is separated from its batch")
    return problems


def _shape_problems(n, m):
    """What a message of its role must contain, so the provider can accept it."""
    role, problems = m.get("role"), []
    if role in ("system", "user") and not m.get("content"):
        problems.append(f"message {n}: a {role} message with no content")
    if role == "tool":
        if _id(m.get("tool_call_id")) is None:
            problems.append(f"message {n}: a tool result with no tool_call_id")
        if not isinstance(m.get("content"), str):
            problems.append(f"message {n}: a tool result whose content isn't text")
    if role == "assistant":
        calls = m.get("tool_calls")
        if calls is not None and not isinstance(calls, list):
            problems.append(f"message {n}: tool_calls isn't a list")
        for k, c in enumerate(calls if isinstance(calls, list) else [], start=1):
            problems += _tool_call_problems(n, k, c)
    return problems


def rule_7_role_order(messages):
    """Every message is well formed for its role (content where the role needs it; tool calls with an
    id, a type, a function name and arguments; tool results with a tool_call_id); the history starts
    with a user (or system) message; tool messages only follow an assistant message with tool calls
    (or another tool message). Written to accept anything: it inspects, it never assumes."""
    problems = []
    for i, m in enumerate(messages):
        n = i + 1
        if not isinstance(m, dict):
            problems.append(f"message {n} isn't an object")
            continue
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            problems.append(f"message {n} has an unknown role {role!r}")
            continue
        problems += _shape_problems(n, m)
        previous = messages[i - 1] if i and isinstance(messages[i - 1], dict) else None   # looked up once, safely
        previous_role = previous.get("role") if previous else None
        if role == "system" and i > 0 and previous_role != "system":
            problems.append(f"message {n}: a system message after the conversation started")
        if role == "tool" and not (previous_role == "tool" or (previous and any(_calls(previous)))):
            problems.append(f"message {n}: a tool result that doesn't follow a tool call")
        if role == "assistant" and not m.get("content") and not any(_calls(m)):
            problems.append(f"message {n}: an assistant message with no text and no tool calls")
    first = next((m.get("role") for m in messages if isinstance(m, dict) and m.get("role") != "system"), None)
    if first not in (None, "user"):
        problems.append(f"the conversation must start with a user message, not {first!r}")
    return problems


def rule_8_seq_contiguous(entries):
    """The stored entries are numbered 1, 2, 3 … with no gaps or repeats."""
    problems = []
    for expected, e in enumerate(entries, start=1):
        if e.seq != expected:
            problems.append(f"entry {expected} has seq {e.seq} (a gap or a repeat in the ledger)")
            break
    return problems


MESSAGE_RULES = {
    "rule_1_calls_match_results": rule_1_calls_match_results,
    "rule_2_each_result_once": rule_2_each_result_once,
    "rule_3_batch_whole": rule_3_batch_whole,
    "rule_7_role_order": rule_7_role_order,
}
ENTRY_RULES = {"rule_8_seq_contiguous": rule_8_seq_contiguous}
RULE_NAMES = (*MESSAGE_RULES, *ENTRY_RULES)


def validate(messages, entries=()):
    """All violations of every rule; an empty list means the history is safe to send.

    Never raises, whatever the history contains: malformed data is a violation, not a crash.
    Rule 7 (each message's role and shape) runs first; rules 1-3 compare messages with each
    other and assume well-formed data, so they only run once the shape is right."""
    shape = rule_7_role_order(messages)
    if shape:
        return [Violation("rule_7_role_order", p) for p in shape]
    found = [Violation(name, p) for name, rule in MESSAGE_RULES.items()
             if name != "rule_7_role_order" for p in rule(messages)]
    found += [Violation(name, p) for name, rule in ENTRY_RULES.items() for p in rule(list(entries))]
    return found
