"""The Saarthi command line: provider setup, the app's tools, and the REPL."""

from datetime import datetime
from zoneinfo import ZoneInfo
import os
import sys

from dotenv import find_dotenv, load_dotenv
from openai import OpenAI

from saarthi.core.assertions import check_trace
from saarthi.core.loop import run
from saarthi.core.otlp import load_trace
from saarthi.core.tracer import Tracer


def make_client():
    """Read .env (searched upward from the current folder) and build the client.

    Returns (client, provider, model); provider is the OpenTelemetry gen_ai.provider.name.
    """
    load_dotenv(find_dotenv(usecwd=True))
    provider = os.environ["PROVIDER"].strip().lower()

    if provider == "claude":
        model = os.environ["CLAUDE_MODEL"]
        client = OpenAI(
            base_url="https://api.anthropic.com/v1/",
            api_key=os.environ["ANTHROPIC_API_KEY"],
        )
    elif provider == "openai":
        model = os.environ["OPENAI_MODEL"]
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    elif provider == "private":
        model = os.environ["PRIVATE_MODEL"]
        client = OpenAI(
            base_url=os.environ["PRIVATE_BASE_URL"],
            api_key=os.environ["PRIVATE_API_KEY"],
        )
    else:
        raise SystemExit("Set PROVIDER in .env to claude, openai, or private.")
    names = {"claude": "anthropic", "openai": "openai", "private": "private"}
    return client, names[provider], model


def get_time(city_timezone):
    now = datetime.now(ZoneInfo(city_timezone))
    return now.strftime("%Y-%m-%d %H:%M %Z")


# The tools this app allows.
TOOLS = {"get_time": get_time}

# What the model sees: a description of each tool it may ask for.
TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current local time for a timezone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city_timezone": {
                        "type": "string",
                        "description": "IANA timezone name, e.g. Asia/Kolkata or Europe/London.",
                    }
                },
                "required": ["city_timezone"],
            },
        },
    }
]


def show_span(span):
    """Echo the interesting spans as they finish (to stderr, so stdout stays the answer)."""
    a = span.attrs
    op = a.get("gen_ai.operation.name")
    if op == "chat":
        reasons = ",".join(a.get("gen_ai.response.finish_reasons") or [])
        print(f"[chat]  turn {a.get('saarthi.turn')}: {reasons or a.get('error.type')}", file=sys.stderr)
    elif op == "execute_tool":
        outcome = a.get("gen_ai.tool.call.result") or f"Error ({a.get('error.type')}): {span.status_message}"
        print(f"[tool]  {a.get('gen_ai.tool.name')} {a.get('gen_ai.tool.call.arguments', '')} -> {outcome}",
              file=sys.stderr)


def show(outcome, tracer):
    if outcome.completed:
        print("Assistant:", outcome.text or "")
    else:
        print(f"Assistant: [{outcome.kind}: {outcome.reason}]")
        if outcome.text:
            print("  partial reply:", outcome.text)
    # Check this run's guarantees from its own trace (ADR-017).
    for problem in check_trace(load_trace(tracer.path(outcome.trace_id))):
        print("[assertion failed]", problem, file=sys.stderr)


def main():
    client, provider, model = make_client()
    # Content capture is opt-in (tool arguments and results); on for the local REPL.
    tracer = Tracer("traces", capture_content=True, echo=show_span)

    def ask(prompt):
        outcome = run(prompt, client=client, provider=provider, model=model, tools=TOOLS,
                      tool_specs=TOOL_SPECS, tracer=tracer)
        show(outcome, tracer)
        return outcome

    if len(sys.argv) > 1:
        outcome = ask(" ".join(sys.argv[1:]))
        sys.exit(0 if outcome.completed else 1)

    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.lower() in {"exit", "quit"}:
            break
        if prompt:
            ask(prompt)


if __name__ == "__main__":
    main()
