"""Our own tracer: nested spans written in OpenTelemetry's standard format, without its library.

    tracer = Tracer("traces")
    with tracer.span("chat gpt-x", kind=KIND_CLIENT, **{"gen_ai.operation.name": "chat"}) as span:
        span.set(**{"gen_ai.response.finish_reasons": ["stop"]})

Each finished span is written at once (synchronously, before the run returns) as one line of
traces/<trace_id>.jsonl in OTLP JSON Lines format (see otlp.py). The trace is evidence for the
trace assertions, so it is never sampled and never batched in the background.

Content (prompts, tool arguments and results) is opt-in, as the GenAI conventions require:
it is recorded only with Tracer(..., capture_content=True). Use span.set_content(...) for it.
"""

import contextvars
import json
import secrets
import time
from contextlib import contextmanager
from pathlib import Path

from saarthi.core import __version__, otlp
from saarthi.core.otlp import KIND_INTERNAL, STATUS_ERROR, STATUS_UNSET

SCOPE = {"name": "saarthi.core", "version": __version__}

# The span currently open in this thread / task, so children find their parent.
_current = contextvars.ContextVar("saarthi_current_span", default=None)


class Span:
    def __init__(self, tracer, trace_id, parent_id, name, kind, attrs):
        self._tracer = tracer
        self.trace_id = trace_id
        self.span_id = secrets.token_hex(8)
        self.parent_id = parent_id
        self.name = name
        self.kind = kind
        self.attrs = {}
        self.set(**attrs)
        self.links = []
        self.status_code = STATUS_UNSET
        self.status_message = None
        self.start_ns = time.time_ns()
        self.end_ns = None

    def set(self, **attrs):
        self.attrs.update({k: v for k, v in attrs.items() if v is not None})

    def set_content(self, **attrs):
        """Sensitive attributes (arguments, results, messages): recorded only when opted in."""
        if self._tracer.capture_content:
            self.set(**attrs)

    def link(self, other, **attrs):
        """Point at a related span that isn't the parent (OpenTelemetry span links)."""
        self.links.append({"trace_id": other.trace_id, "span_id": other.span_id, "attrs": attrs})

    def error(self, error_type, message=None):
        """Mark the operation failed: status ERROR plus error.type (the recording-errors rule)."""
        self.status_code = STATUS_ERROR
        self.status_message = message
        self.set(**{"error.type": error_type})


class Tracer:
    def __init__(self, directory, *, service="saarthi", version=__version__,
                 capture_content=False, echo=None):
        """directory: where trace files go.  echo: optional callable(span) run as each span ends."""
        self.directory = Path(directory)
        self.resource = {"service.name": service, "service.version": version}
        self.capture_content = capture_content
        self.echo = echo

    def path(self, trace_id):
        return self.directory / f"{trace_id}.jsonl"

    @contextmanager
    def span(self, name, *, kind=KIND_INTERNAL, **attrs):
        parent = _current.get()
        trace_id = parent.trace_id if parent else secrets.token_hex(16)
        span = Span(self, trace_id, parent.span_id if parent else None, name, kind, attrs)
        token = _current.set(span)
        try:
            yield span
        except BaseException as e:
            span.error(type(e).__name__, str(e) or None)
            raise
        finally:
            _current.reset(token)
            span.end_ns = time.time_ns()
            self._write(span)

    def _write(self, span):
        self.directory.mkdir(parents=True, exist_ok=True)
        line = json.dumps(otlp.encode_span(span, self.resource, SCOPE), default=str)
        with open(self.path(span.trace_id), "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.echo:
            self.echo(span)
