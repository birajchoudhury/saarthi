# Saarthi (सारथी)

An agent harness for agents you can trust with real actions. Any model, any tool, any channel; actions approved exactly as they'll run, done once even after a crash, and every run checked against its traces.

## Layout

```text
src/saarthi/           the app: command line, provider setup, the app's tools
src/saarthi/core/      the harness library (never imports from outside saarthi.core)
tests/                 unittest, with a fake client (no network)
```

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -e .          # once; installs the `saarthi` command
cp .env.example .env                # then fill in your provider and key
.venv/bin/saarthi "What time is it in Tokyo?"
.venv/bin/saarthi                   # interactive
.venv/bin/python -m unittest         # tests, no network
.venv/bin/python -m saarthi.core.assertions traces/   # check every recorded run
.venv/bin/python -m saarthi.core.export traces/       # send them to an OpenTelemetry collector (localhost:4318)
```

Every run writes its spans to `traces/<trace_id>.jsonl` (ignored by git) in OpenTelemetry's standard form: GenAI semantic-convention names, OTLP JSON Lines. Any OpenTelemetry tool can read them; no OpenTelemetry library is used.

## Progress

- **Day 1:** the minimal loop: one tool, a turn limit, any OpenAI-compatible provider.
- **Day 2:** every run ends with exactly one `Outcome` (completed, budget_exhausted, refused, failed); stop reasons respected, so a cut-off reply is never an answer and its tool calls never run; bad tool arguments go back to the model instead of crashing; our own tracer speaking OpenTelemetry exactly (GenAI conventions, OTLP JSON Lines files, an exporter); two trace assertions checked on every run.
