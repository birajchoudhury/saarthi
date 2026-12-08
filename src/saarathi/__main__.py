"""The Saarathi command line: provider setup, the app's tools, and the REPL."""

from datetime import datetime
from zoneinfo import ZoneInfo
import os
import sys

from dotenv import find_dotenv, load_dotenv
from openai import OpenAI

from saarathi.core.loop import run


def make_client():
    """Read .env (searched upward from the current folder) and build the client."""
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
    return client, model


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


def main():
    client, model = make_client()

    def ask(prompt):
        return run(prompt, client=client, model=model, tools=TOOLS, tool_specs=TOOL_SPECS)

    if len(sys.argv) > 1:
        print(ask(" ".join(sys.argv[1:])))
        return

    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.lower() in {"exit", "quit"}:
            break
        if prompt:
            print("Assistant:", ask(prompt))


if __name__ == "__main__":
    main()
