# Saarathi (सारथी)

An agent harness for agents you can trust with real actions. Any model, any tool, any channel; actions approved exactly as they'll run, done once even after a crash, and every run checked against its traces.


## Layout

```text
src/saarathi/           the app: command line, provider setup, the app's tools
src/saarathi/core/      the harness library (never imports from outside saarathi.core)
tests/                  tests
```

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -e .          # once; installs the `saarathi` command
cp .env.example .env                # then fill in your provider and key
.venv/bin/saarathi "What time is it in Tokyo?"
.venv/bin/saarathi                   # interactive
```

## Progress

- **Day 1:** the minimal loop: one tool, a turn limit, any OpenAI-compatible provider.
