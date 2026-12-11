"""The agent loop: the model picks tools, the harness runs them, until the run ends in one Outcome."""

import json
import time
from dataclasses import dataclass, replace
from typing import Literal
from urllib.parse import urlsplit

from saarthi.core.otlp import KIND_CLIENT, KIND_INTERNAL, STATUS_ERROR
from saarthi.core.outcome import Outcome
from saarthi.core.reply import ReplyAssembler, reply_from_response
from saarthi.core.transcript import (COMPLETE_REPLIES, CorruptTranscript, MemoryStore, context_messages,
                                     make_entry, new_conversation_id)
from saarthi.core.validator import RULE_NAMES, validate

PREVIEW = 500  # characters of arguments / results kept in the trace


# ---------------------------------------------------------------- interpret

@dataclass(frozen=True)
class Decision:
    kind: Literal["answer", "tools", "truncated", "blocked", "unknown", "incomplete", "malformed", "empty"]
    finish_reason: str | None


def interpret(reply):
    """Classify one model reply (a `Reply`) before acting on it. Pure: no I/O, no side effects.

    The order of the checks is the safety rule: an incomplete, cut-off or blocked reply wins
    over whatever it contains, so tool calls from such a reply never run.
    """
    reason = reply.finish_reason
    if reply.incomplete:
        return Decision("incomplete", reason)      # the stream broke off: nothing in it is trustworthy
    if reason == "length":
        return Decision("truncated", reason)
    if reason == "content_filter":
        return Decision("blocked", reason)
    if reply.tool_calls and reply.malformed():
        return Decision("malformed", reason)       # a call with no id or name can't be run or answered
    if reply.tool_calls and reason in ("tool_calls", "stop"):
        # Some providers report "stop" even when the reply carries tool calls.
        return Decision("tools", reason)
    if reason == "stop":
        if not (reply.text or "").strip():
            return Decision("empty", reason)       # it finished, but said nothing: there's no answer to keep
        return Decision("answer", reason)
    return Decision("unknown", reason)  # never guess


# ---------------------------------------------------------------- tools

def parse_arguments(raw):
    """Tool arguments from the model -> (dict, None) or (None, problem). Never raises."""
    if raw is None or not raw.strip():
        return {}, None  # some providers send "" for a tool without parameters
    try:
        args = json.loads(raw)
    except json.JSONDecodeError as e:
        return None, (f"arguments were not valid JSON ({e.msg} at position {e.pos}). "
                      "Send the call again with valid JSON.")
    if not isinstance(args, dict):
        return None, f"arguments must be a JSON object, got {type(args).__name__}. Send the call again."
    return args, None


def execute(tools, name, arguments):
    if name not in tools:
        raise LookupError(f"unknown tool {name!r}; available: {', '.join(sorted(tools))}")
    return tools[name](**arguments)


def _preview(text):
    text = str(text)
    return text if len(text) <= PREVIEW else text[:PREVIEW] + f"… ({len(text)} chars)"


def _server(client):
    """server.address / server.port from the client's base URL, when it has one."""
    url = urlsplit(str(getattr(client, "base_url", "") or ""))
    if not url.hostname:
        return {}
    return {"server.address": url.hostname,
            "server.port": url.port or (443 if url.scheme == "https" else 80)}


def error_type(reason):
    """The error.type for a failed outcome: the part of its reason before the first colon.
    Recording a failure must never fail itself, so a missing reason gives "failed"."""
    return (reason or "").split(":")[0].strip() or "failed"


# ---------------------------------------------------------------- the history check

def estimate_tokens(messages, tool_specs):
    """A rough size estimate (about 4 characters per token); real counting comes with providers."""
    return (len(json.dumps(messages, default=str)) + len(json.dumps(tool_specs, default=str))) // 4


def check_history(tracer, conversation_id, entries, messages, tool_specs):
    """Validate what is about to be sent, in its own span. Returns (violations, estimated_tokens)."""
    estimated = estimate_tokens(messages, tool_specs)
    with tracer.span("validate_transcript", kind=KIND_INTERNAL, **{
        "gen_ai.conversation.id": conversation_id,
        "saarthi.validation.rules": list(RULE_NAMES),
        "saarthi.validation.messages": len(messages),
        "saarthi.context.estimated_tokens": estimated,
    }) as span:
        violations = validate(messages, entries)
        if violations:
            span.set(**{"saarthi.validation.problems": [str(v) for v in violations]})
            span.error("invalid_transcript", str(violations[0]))
    return violations, estimated


# ---------------------------------------------------------------- run
#
# Spans follow the OpenTelemetry GenAI semantic conventions
# (github.com/open-telemetry/semantic-conventions-genai; status: Development):
#   invoke_agent saarthi    INTERNAL   the whole run (an in-process agent)
#     validate_transcript   INTERNAL   the history check before each model call (our own span)
#     chat {model}          CLIENT     one model call
#     execute_tool {name}   INTERNAL   one tool call, a sibling of the chat span, linked to it
# Every span carries gen_ai.conversation.id. Our own attributes use the saarthi.* prefix.

AGENT = "saarthi"


def run(prompt, *, client, provider, model, tools, tool_specs, tracer,
        store=None, conversation_id=None, max_turns=5, max_context_tokens=100_000,
        stream=True, stream_usage=True, on_text=None):
    """Run one prompt in a conversation. Always returns exactly one Outcome, recorded on the agent span.

    client              an OpenAI-compatible client (anything with chat.completions.create)
    provider            gen_ai.provider.name, e.g. "openai", "anthropic", "aws.bedrock"
    tools               name -> Python function the harness is allowed to run
    tool_specs          what the model sees: a description of each tool it may ask for
    tracer              where the spans go (saarthi.core.tracer.Tracer)
    store               where the conversation is recorded (a ConversationStore); None = in memory only
    conversation_id     which conversation to continue; None = start a new one
    max_context_tokens  the size guard: above this estimate the history isn't sent (context_full)
    stream              ask for the reply as a stream, and assemble it ourselves (ReplyAssembler)
    stream_usage        ask the provider to report token usage at the end of the stream
    on_text             called with each new piece of text as it arrives (e.g. to print it live)
    """
    store = store if store is not None else MemoryStore()
    conversation_id = conversation_id or new_conversation_id()
    conv = {"gen_ai.conversation.id": conversation_id}
    turns = 0
    tokens = {"in": 0, "out": 0}
    last_reasons = None
    run_id = None
    entries = []

    def record(kind, message, finish_reason=None, in_context=True):
        """Append one entry to the ledger now, as it happens (never at the end of the run)."""
        seq = entries[-1].seq + 1 if entries else 1
        entry = make_entry(conversation_id, seq, kind, message, run_id=run_id,
                           provider=provider, model=model, finish_reason=finish_reason, in_context=in_context)
        store.append(entry, expected_seq=seq)
        entries.append(entry)

    def loop():
        nonlocal turns, last_reasons
        try:
            entries.extend(store.load(conversation_id))
        except CorruptTranscript as e:
            return Outcome("failed", reason=f"invalid_transcript: {e}")
        record("user_input", {"role": "user", "content": prompt})

        for turn in range(1, max_turns + 1):
            turns = turn
            messages = context_messages(entries)
            violations, estimated = check_history(tracer, conversation_id, entries, messages, tool_specs)
            if violations:
                return Outcome("failed", turns=turn - 1, reason=f"invalid_transcript: {violations[0]}")
            if estimated > max_context_tokens:
                return Outcome("budget_exhausted", turns=turn - 1, reason="context_full")

            with tracer.span(f"chat {model}", kind=KIND_CLIENT, **{
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": provider,
                "gen_ai.request.model": model,
                **conv,
                "saarthi.turn": turn,
                "saarthi.context.estimated_tokens": estimated,
                **_server(client),
            }) as model_span:
                reply, stream_stats = call_model(messages)   # from here on, only our own type
                decision = interpret(reply)
                tokens["in"] += reply.input_tokens or 0
                tokens["out"] += reply.output_tokens or 0
                # Only what the provider actually sent: no finish reason at all is recorded as none.
                last_reasons = [decision.finish_reason] if decision.finish_reason else None
                model_span.set(**{
                    "gen_ai.response.id": reply.response_id,
                    "gen_ai.response.model": reply.model,
                    "gen_ai.response.finish_reasons": last_reasons,
                    "gen_ai.usage.input_tokens": reply.input_tokens,
                    "gen_ai.usage.output_tokens": reply.output_tokens,
                    "saarthi.decision": decision.kind,
                    "saarthi.stream": stream,
                    **stream_stats,
                })
                if reply.incomplete:
                    model_span.error("stream_incomplete", reply.incomplete)
                elif decision.kind == "malformed":
                    model_span.error("malformed_reply", reply.malformed())
            # The reply goes in the ledger whatever it is; context_messages() decides what is shown.
            # An incomplete or malformed reply is kept without a finish reason: in the ledger, out of the context.
            # Only a reply used as an answer or for its tool calls goes back into the context; every
            # other reply stays in the ledger, with the finish reason the provider actually sent.
            record("model_message", reply.message(), decision.finish_reason,
                   in_context=decision.kind in ("answer", "tools"))

            if decision.kind == "incomplete":
                return Outcome("failed", text=reply.text, turns=turn, reason=f"stream_incomplete: {reply.incomplete}")
            if decision.kind == "malformed":
                return Outcome("failed", text=reply.text, turns=turn, reason=f"malformed_reply: {reply.malformed()}")
            if decision.kind == "empty":
                return Outcome("failed", turns=turn, reason="empty_reply: the model finished without saying anything")
            if decision.kind == "answer":
                return Outcome("completed", text=reply.text, turns=turn)
            if decision.kind == "truncated":
                return Outcome("budget_exhausted", text=reply.text, reason="truncated", turns=turn)
            if decision.kind == "blocked":
                return Outcome("refused", text=reply.text, reason="content_filter", turns=turn)
            if decision.kind == "unknown":
                return Outcome("failed", text=reply.text, turns=turn,
                               reason=f"unexpected_finish_reason: {decision.finish_reason!r}")

            # decision.kind == "tools": run each call; each result is recorded as soon as it exists.
            for call in reply.tool_calls:
                content = run_tool(call, model_span)
                record("tool_result", {"role": "tool", "tool_call_id": call.id, "content": content})

        return Outcome("budget_exhausted", reason="max_turns", turns=turns)

    def call_model(messages):
        """One model call, streamed or not. Returns (Reply, stream statistics for the chat span)."""
        request = {"model": model, "messages": messages, "tools": tool_specs}
        if not stream:
            return reply_from_response(client.chat.completions.create(**request)), {}
        request["stream"] = True
        if stream_usage:
            request["stream_options"] = {"include_usage": True}
        assembler = ReplyAssembler()
        started = time.monotonic()
        first_token_ms = None
        chunks = client.chat.completions.create(**request)   # not "stream": that's run()'s option
        broke_off = None
        try:
            it = iter(chunks)
            while True:
                try:
                    chunk = next(it)                    # only fetching the next chunk can "break off";
                except StopIteration:                   # an error in feed() or on_text() is our own,
                    break                               # and surfaces as itself
                except Exception as e:                  # (Ctrl-C isn't an Exception: the run ends cancelled)
                    broke_off = f"{type(e).__name__}: {e}"
                    break
                piece = assembler.feed(chunk)
                if first_token_ms is None and assembler.has_content:
                    first_token_ms = round((time.monotonic() - started) * 1000, 1)
                if piece and on_text:
                    on_text(piece)                      # show it now; don't wait for the whole reply
        finally:
            close = getattr(chunks, "close", None)      # release the connection, however we leave
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        reply = assembler.reply()
        stats = {"saarthi.stream.chunks": assembler.chunks,
                 "saarthi.stream.time_to_first_token_ms": first_token_ms}
        if reply.finish_reason is None:                 # no finish reason: the reply never finished
            reply = replace(reply, incomplete=broke_off or "the stream ended without a finish reason")
        elif broke_off:                                 # it finished; only what came after (usage) was lost
            stats["saarthi.stream.error_after_finish"] = broke_off
        stats["saarthi.stream.complete"] = not reply.incomplete
        return reply, stats

    def answer_unfinished_calls():
        """Record a result for every call of this run's last reply that hasn't got one yet.

        Only a reply written by *this* run, and one the model will see again (it ended normally),
        can have calls waiting for results. Older replies, and cut-off ones that stay in the
        ledger but out of the context, must never be answered: a result after a reply that isn't
        sent would break the history for every later prompt."""
        try:
            last = next((e for e in reversed(entries) if e.kind == "model_message"), None)
            if (last is None or last.run_id != run_id or not last.in_context or last.finish_reason not in COMPLETE_REPLIES
                    or not last.message.get("tool_calls")):
                return
            done = {e.message.get("tool_call_id") for e in entries[entries.index(last) + 1:]
                    if e.kind == "tool_result"}
            for call in last.message["tool_calls"]:
                if call.get("id") not in done:
                    record("tool_result", {"role": "tool", "tool_call_id": call.get("id"),
                                           "content": "Error: cancelled: the user interrupted the run "
                                                      "before this tool finished"})
        except Exception:
            pass   # if even this fails, the validator reports the conversation on the next prompt

    def run_tool(call, requested_by):
        name, raw = call.name, call.arguments
        with tracer.span(f"execute_tool {name}", kind=KIND_INTERNAL, **{
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": name,
            "gen_ai.tool.call.id": call.id,
            "gen_ai.tool.type": "function",
            **conv,
        }) as tool_span:
            tool_span.link(requested_by, **{"saarthi.link.type": "requested_by"})
            tool_span.set_content(**{"gen_ai.tool.call.arguments": _preview(raw)})
            args, problem = parse_arguments(raw)
            error_type = "invalid_arguments" if problem else None
            if problem is None and name not in tools:
                # Checked up front, never inferred from an exception type: a tool's own
                # KeyError (e.g. ZoneInfoNotFoundError) must not look like "no such tool".
                problem = f"unknown tool {name!r}; available: {', '.join(sorted(tools))}"
                error_type = "unknown_tool"
            if problem is None:
                try:
                    result = str(execute(tools, name, args))
                except Exception as e:  # a tool failure is feedback for the model, not a crash
                    problem, error_type = f"{type(e).__name__}: {e}", type(e).__name__
            if problem:
                tool_span.error(error_type, problem)
                return f"Error: {problem}"
            tool_span.set_content(**{"gen_ai.tool.call.result": _preview(result)})
            return result

    # The only place a run ends.
    with tracer.span(f"invoke_agent {AGENT}", kind=KIND_INTERNAL, **{
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": AGENT,
        "gen_ai.agent.invocation.root": True,
        "gen_ai.provider.name": provider,
        "gen_ai.request.model": model,
        **conv,
        "saarthi.max_turns": max_turns,
    }) as run_span:
        run_id = run_span.trace_id
        try:
            outcome = loop()
        except KeyboardInterrupt:
            # Ctrl-C: stop, but leave the conversation valid. A tool call that never got its
            # result would make every later prompt in this conversation fail validation.
            answer_unfinished_calls()
            outcome = Outcome("cancelled", reason="interrupted", turns=turns)
        except Exception as e:
            outcome = Outcome("failed", reason=f"{type(e).__name__}: {e}", turns=turns)
            run_span.error(type(e).__name__, str(e) or None)
        if outcome.kind == "failed" and run_span.status_code != STATUS_ERROR:
            run_span.error(error_type(outcome.reason), outcome.reason)
        run_span.set(**{
            "gen_ai.response.finish_reasons": last_reasons,
            "gen_ai.usage.input_tokens": tokens["in"],
            "gen_ai.usage.output_tokens": tokens["out"],
            "saarthi.outcome.kind": outcome.kind,
            "saarthi.outcome.reason": outcome.reason,
            "saarthi.turns": outcome.turns,
            "saarthi.transcript.entries": len(entries),
        })
    return replace(outcome, trace_id=run_span.trace_id, conversation_id=conversation_id)
