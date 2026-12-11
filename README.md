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
.venv/bin/saarthi                   # interactive: one conversation per session; /new starts another
.venv/bin/saarthi --conversation <id> "and London?"   # continue a saved conversation
.venv/bin/python -m unittest         # tests, no network
.venv/bin/python -m saarthi.core.assertions traces/   # check every recorded run
.venv/bin/python -m saarthi.core.export traces/       # send them to an OpenTelemetry collector (localhost:4318)
```

Every conversation is recorded in `conversations/<id>.jsonl`, one numbered entry per message, written as it happens (ignored by git: it holds everything said). Every run writes its spans to `traces/<trace_id>.jsonl` (ignored by git) in OpenTelemetry's standard form: GenAI semantic-convention names, OTLP JSON Lines. Any OpenTelemetry tool can read them; no OpenTelemetry library is used.

## Progress

- **Day 1:** the minimal loop: one tool, a turn limit, any OpenAI-compatible provider.
- **Day 2:** every run ends with exactly one `Outcome` (completed, budget_exhausted, refused, failed); stop reasons respected, so a cut-off reply is never an answer and its tool calls never run; bad tool arguments go back to the model instead of crashing; our own tracer speaking OpenTelemetry exactly (GenAI conventions, OTLP JSON Lines files, an exporter); two trace assertions checked on every run.
- **Day 3:** conversations that remember: each message recorded as it happens in an append-only, numbered transcript (`JsonlStore`, `MemoryStore`, one conformance suite); a validator checks the history before every model call (calls match results, each result once, batches whole, role order, no gaps) and a damaged history is never sent; a size guard (`context_full`); `convert_time`; a third trace assertion: every model call was validated first.
- **Day 4:** streaming. Replies arrive as a stream and are assembled by our own `ReplyAssembler` (property-tested against the non-streamed reply); the REPL prints text as it arrives; a stream that breaks off or ends without a finish reason is an incomplete reply that is never acted on. Chat spans record the chunk count and time to first token; a fourth trace assertion: no tool ran from an incomplete stream. `STREAM_USAGE=false` for servers that reject `stream_options`.
