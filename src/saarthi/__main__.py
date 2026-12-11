"""The Saarthi command line: provider setup, the app's tools, and the REPL."""

import argparse
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import os
import sys

from saarthi.core.assertions import check_trace
from saarthi.core.loop import run
from saarthi.core.otlp import load_trace
from saarthi.core.tracer import Tracer
from saarthi.core.transcript import JsonlStore, new_conversation_id


def make_client():
    """Read .env (searched upward from the current folder) and build the client.

    Returns (client, provider, model); provider is the OpenTelemetry gen_ai.provider.name.
    """
    # Imported here, not at the top: the tools and the rest of this module work (and can be
    # tested) without the provider SDK installed.
    from dotenv import find_dotenv, load_dotenv
    from openai import OpenAI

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


def _fmt(moment):
    """Both 24-hour and 12-hour forms, so the model never has to convert (it got 23:24 wrong once)."""
    twelve = moment.strftime("%I:%M %p").lstrip("0")
    return f"{moment:%a %Y-%m-%d %H:%M %Z} ({twelve})"


def get_time(city_timezone):
    return _fmt(datetime.now(ZoneInfo(city_timezone)))


def convert_time(time, from_timezone, to_timezone):
    """time: "HH:MM" (today in from_timezone) or "YYYY-MM-DD HH:MM".

    Daylight saving makes some local times special: in the spring gap a time doesn't exist (an error
    the model can act on), and in the autumn overlap it happens twice (both conversions are given)."""
    source, target = ZoneInfo(from_timezone), ZoneInfo(to_timezone)
    if len(time.strip()) <= 5:
        today = datetime.now(source).date()
        naive = datetime.strptime(f"{today} {time.strip()}", "%Y-%m-%d %H:%M")
    else:
        naive = datetime.strptime(time.strip(), "%Y-%m-%d %H:%M")
    first, second = naive.replace(tzinfo=source, fold=0), naive.replace(tzinfo=source, fold=1)
    if first.astimezone(timezone.utc).astimezone(source).replace(tzinfo=None) != naive:
        raise ValueError(f"{naive:%Y-%m-%d %H:%M} doesn't exist in {from_timezone}: "
                         "the clocks jump forward past it (daylight saving)")
    if first.utcoffset() != second.utcoffset():
        return (f"{naive:%Y-%m-%d %H:%M} happens twice in {from_timezone} (the clocks go back): "
                f"the first time {_fmt(first)} = {_fmt(first.astimezone(target))}; "
                f"the second time {_fmt(second)} = {_fmt(second.astimezone(target))}")
    return f"{_fmt(first)} = {_fmt(first.astimezone(target))}"


# The tools this app allows.
TOOLS = {"get_time": get_time, "convert_time": convert_time}

_TZ = "IANA timezone name, e.g. Asia/Kolkata or Europe/London."

# What the model sees: a description of each tool it may ask for.
TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current local time for a timezone.",
            "parameters": {
                "type": "object",
                "properties": {"city_timezone": {"type": "string", "description": _TZ}},
                "required": ["city_timezone"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_time",
            "description": "Convert a time from one timezone to another. Use this instead of "
                           "working out time differences yourself.",
            "parameters": {
                "type": "object",
                "properties": {
                    "time": {"type": "string",
                             "description": 'The time to convert: "HH:MM" (today) or "YYYY-MM-DD HH:MM".'},
                    "from_timezone": {"type": "string", "description": _TZ},
                    "to_timezone": {"type": "string", "description": _TZ},
                },
                "required": ["time", "from_timezone", "to_timezone"],
            },
        },
    },
]


class LivePrinter:
    """Prints a reply's text as it streams in: "Assistant: " once, then each piece as it arrives.
    Remembers whether the current line is unfinished, so other output starts on a new line."""

    def __init__(self, out=sys.stdout):
        self.out = out
        self.printed = False      # did this run print any streamed text?
        self.mid_line = False

    def __call__(self, text):
        if not self.printed:
            print("Assistant: ", end="", file=self.out)
            self.printed = True
        print(text, end="", flush=True, file=self.out)
        self.mid_line = not text.endswith("\n")

    def end_line(self):
        if self.mid_line:
            print(file=self.out, flush=True)
            self.mid_line = False


def show_span(span, printer=None):
    """Echo the interesting spans as they finish (to stderr, so stdout stays the answer)."""
    if printer:
        printer.end_line()        # don't glue a [chat] line onto streamed text
    a = span.attrs
    op = a.get("gen_ai.operation.name")
    if op == "chat":
        reasons = ",".join(a.get("gen_ai.response.finish_reasons") or [])
        print(f"[chat]  turn {a.get('saarthi.turn')}: {reasons or a.get('error.type')}", file=sys.stderr)
    elif op == "execute_tool":
        outcome = a.get("gen_ai.tool.call.result") or f"Error ({a.get('error.type')}): {span.status_message}"
        print(f"[tool]  {a.get('gen_ai.tool.name')} {a.get('gen_ai.tool.call.arguments', '')} -> {outcome}",
              file=sys.stderr)


DEFAULT_MAX_CONTEXT_TOKENS = 100_000


def max_context_tokens(cli_value, environ=os.environ):
    """The size guard's limit: the command-line option, else MAX_CONTEXT_TOKENS in the environment
    (.env), else the default. Day 16 replaces this with a budget per model."""
    if cli_value is not None:
        value = cli_value
    elif environ.get("MAX_CONTEXT_TOKENS", "").strip():
        raw = environ["MAX_CONTEXT_TOKENS"].strip()
        try:
            value = int(raw)
        except ValueError:
            raise SystemExit(f"MAX_CONTEXT_TOKENS: the context limit must be a whole number of tokens "
                             f"(like 24000), not {raw!r}") from None
    else:
        value = DEFAULT_MAX_CONTEXT_TOKENS
    if value <= 0:
        raise SystemExit(f"the context limit must be a positive number of tokens, not {value}")
    return value


HINTS = {
    "empty_reply": "The model finished without saying anything. Your message is saved: just ask again.",
    "malformed_reply": "The model sent a tool call that couldn't be used, so nothing in it was acted on. "
                       "Your message is saved: just ask again.",
    "stream_incomplete": "The reply broke off before it finished, so nothing in it was acted on. "
                         "Your message is saved: just ask again.",
    "context_full": "This conversation is too long to send. Type /new to start a fresh one.",
    "invalid_transcript": "This conversation's saved history is damaged, so it wasn't sent. "
                          "Type /new to start a fresh one.",
}


def show(outcome, tracer, printer=None):
    streamed = bool(printer and printer.printed)      # the text is already on screen
    if printer:
        printer.end_line()
    if outcome.completed:
        if not streamed:
            print("Assistant:", outcome.text or "")
    else:
        print(f"Assistant: [{outcome.kind}: {outcome.reason}]")
        if outcome.text and not streamed:
            print("  partial reply:", outcome.text)
        hint = HINTS.get((outcome.reason or "").split(":")[0])
        if hint:
            print("  " + hint)
    # Check this run's guarantees from its own trace (ADR-017).
    for problem in check_trace(load_trace(tracer.path(outcome.trace_id))):
        print("[assertion failed]", problem, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(prog="saarthi", description="Talk to Saarthi.")
    parser.add_argument("--conversation", metavar="ID", help="continue a saved conversation")
    parser.add_argument("--max-context-tokens", type=int, metavar="N",
                        help=f"the size guard: don't send more than about N tokens (default: MAX_CONTEXT_TOKENS "
                             f"in .env, else {DEFAULT_MAX_CONTEXT_TOKENS:,}); set it below your model's context window")
    parser.add_argument("prompt", nargs="*", help="ask one question and exit (no prompt: interactive)")
    args = parser.parse_args()

    client, provider, model = make_client()
    # Content capture is opt-in (tool arguments and results); on for the local REPL.
    printer = LivePrinter()
    tracer = Tracer("traces", capture_content=True, echo=lambda span: show_span(span, printer))
    # Some OpenAI-compatible servers reject stream_options; STREAM_USAGE=false turns it off.
    stream_usage = os.environ.get("STREAM_USAGE", "true").strip().lower() not in ("false", "0", "no")
    store = JsonlStore("conversations")
    conversation = args.conversation or new_conversation_id()
    max_context = max_context_tokens(args.max_context_tokens)

    def ask(prompt):
        printer.printed = printer.mid_line = False
        outcome = run(prompt, client=client, provider=provider, model=model, tools=TOOLS,
                      tool_specs=TOOL_SPECS, tracer=tracer, store=store, conversation_id=conversation,
                      max_context_tokens=max_context, stream_usage=stream_usage, on_text=printer)
        show(outcome, tracer, printer)
        return outcome

    if args.prompt:
        outcome = ask(" ".join(args.prompt))
        print(f"(conversation {conversation}: continue with --conversation {conversation})", file=sys.stderr)
        sys.exit(0 if outcome.completed else 1)

    print(f"Conversation {conversation}  ·  /new starts a fresh one  ·  exit to quit", file=sys.stderr)
    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.lower() in {"exit", "quit"}:
            break
        if prompt == "/new":
            conversation = new_conversation_id()
            print(f"Conversation {conversation}", file=sys.stderr)
            continue
        if prompt:
            try:
                ask(prompt)
            except KeyboardInterrupt:
                print("\n[interrupted]", file=sys.stderr)
    print(f"(continue later with: saarthi --conversation {conversation})", file=sys.stderr)


if __name__ == "__main__":
    main()
