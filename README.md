# Saarathi (सारथी)

A personal AI assistant, and the agent harness under it, built by hand one day at a time.
The design, decisions and day-by-day plan live in the PersonalAssistant project
(`design/`, `build/BUILD-PLAN.md`, `build/days/`).

## Layout

```text
src/saarathi/           the app: command line, provider setup, the app's tools
src/saarathi/core/      the harness library (never imports from outside saarathi.core)
tests/                 from day 2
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
- **Day 2 (next):** every run ends with exactly one outcome (stop reasons, guarded parsing, a JSONL tracer, the first trace assertion).
