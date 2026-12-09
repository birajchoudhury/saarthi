"""The agent loop: the model picks tools, the harness runs them, until the run ends in one Outcome."""

import json
from dataclasses import dataclass, replace
from typing import Literal
from urllib.parse import urlsplit

from saarthi.core.otlp import KIND_CLIENT, KIND_INTERNAL, STATUS_ERROR
from saarthi.core.outcome import Outcome

PREVIEW = 500  # characters of arguments / results kept in the trace


# ---------------------------------------------------------------- interpret

@dataclass(frozen=True)
class Decision:
    kind: Literal["answer", "tools", "truncated", "blocked", "unknown"]
    finish_reason: str | None


def interpret(response):
    """Classify one model reply before acting on it. Pure: no I/O, no side effects.

    The order of the checks is the safety rule: a cut-off or blocked reply wins
    over whatever it contains, so tool calls from a truncated reply never run.
    """
    choice = response.choices[0]
    reason = choice.finish_reason
    if reason == "length":
        return Decision("truncated", reason)
    if reason == "content_filter":
        return Decision("blocked", reason)
    if choice.message.tool_calls and reason in ("tool_calls", "stop"):
        # Some providers report "stop" even when the reply carries tool calls.
        return Decision("tools", reason)
    if reason == "stop":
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


def _usage(response):
    usage = getattr(response, "usage", None)
    return (getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None))


def _server(client):
    """server.address / server.port from the client's base URL, when it has one."""
    url = urlsplit(str(getattr(client, "base_url", "") or ""))
    if not url.hostname:
        return {}
    return {"server.address": url.hostname,
            "server.port": url.port or (443 if url.scheme == "https" else 80)}


# ---------------------------------------------------------------- run
#
# Spans follow the OpenTelemetry GenAI semantic conventions
# (github.com/open-telemetry/semantic-conventions-genai; status: Development):
#   invoke_agent saarthi    INTERNAL   the whole run (an in-process agent)
#     chat {model}          CLIENT     one model call
#     execute_tool {name}   INTERNAL   one tool call, a sibling of the chat span, linked to it
# Our own attributes, which have no standard name, use the saarthi.* prefix.

AGENT = "saarthi"


def run(prompt, *, client, provider, model, tools, tool_specs, tracer, max_turns=5):
    """Run one prompt. Always returns exactly one Outcome, and records it on the agent span.

    client      an OpenAI-compatible client (anything with chat.completions.create)
    provider    gen_ai.provider.name, e.g. "openai", "anthropic", "aws.bedrock"
    tools       name -> Python function the harness is allowed to run
    tool_specs  what the model sees: a description of each tool it may ask for
    tracer      where the spans go (saarthi.core.tracer.Tracer)
    """
    turns = 0
    tokens = {"in": 0, "out": 0}
    last_reasons = None

    def loop():
        nonlocal turns, last_reasons
        messages = [{"role": "user", "content": prompt}]

        for turn in range(1, max_turns + 1):
            turns = turn
            with tracer.span(f"chat {model}", kind=KIND_CLIENT, **{
                "gen_ai.operation.name": "chat",
                "gen_ai.provider.name": provider,
                "gen_ai.request.model": model,
                "saarthi.turn": turn,
                **_server(client),
            }) as model_span:
                response = client.chat.completions.create(
                    model=model, messages=messages, tools=tool_specs)
                decision = interpret(response)
                input_tokens, output_tokens = _usage(response)
                tokens["in"] += input_tokens or 0
                tokens["out"] += output_tokens or 0
                last_reasons = [decision.finish_reason or "unknown"]
                model_span.set(**{
                    "gen_ai.response.id": getattr(response, "id", None),
                    "gen_ai.response.model": getattr(response, "model", None),
                    "gen_ai.response.finish_reasons": last_reasons,
                    "gen_ai.usage.input_tokens": input_tokens,
                    "gen_ai.usage.output_tokens": output_tokens,
                    "saarthi.decision": decision.kind,
                })
            message = response.choices[0].message

            if decision.kind == "answer":
                return Outcome("completed", text=message.content, turns=turn)
            if decision.kind == "truncated":
                return Outcome("budget_exhausted", text=message.content, reason="truncated", turns=turn)
            if decision.kind == "blocked":
                return Outcome("refused", text=message.content, reason="content_filter", turns=turn)
            if decision.kind == "unknown":
                return Outcome("failed", text=message.content, turns=turn,
                               reason=f"unexpected finish_reason {decision.finish_reason!r}")

            # decision.kind == "tools": keep the request in the history, run each call.
            messages.append(message.model_dump(exclude_none=True))
            for call in message.tool_calls:
                content = run_tool(call, model_span)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": content})

        return Outcome("budget_exhausted", reason="max_turns", turns=turns)

    def run_tool(call, requested_by):
        name, raw = call.function.name, call.function.arguments
        with tracer.span(f"execute_tool {name}", kind=KIND_INTERNAL, **{
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": name,
            "gen_ai.tool.call.id": call.id,
            "gen_ai.tool.type": "function",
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
        "saarthi.max_turns": max_turns,
    }) as run_span:
        try:
            outcome = loop()
        except Exception as e:
            outcome = Outcome("failed", reason=f"{type(e).__name__}: {e}", turns=turns)
            run_span.error(type(e).__name__, str(e) or None)
        if outcome.kind == "failed" and run_span.status_code != STATUS_ERROR:
            run_span.error("unexpected_finish_reason", outcome.reason)
        run_span.set(**{
            "gen_ai.response.finish_reasons": last_reasons,
            "gen_ai.usage.input_tokens": tokens["in"],
            "gen_ai.usage.output_tokens": tokens["out"],
            "saarthi.outcome.kind": outcome.kind,
            "saarthi.outcome.reason": outcome.reason,
            "saarthi.turns": outcome.turns,
        })
    return replace(outcome, trace_id=run_span.trace_id)
