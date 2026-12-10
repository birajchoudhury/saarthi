"""Shared test setup: run a prompt against a FakeClient with a spy tool, tracing into a temp folder."""

import tempfile
import unittest

from saarthi.core.assertions import check_trace
from saarthi.core.loop import run
from saarthi.core.otlp import load_trace
from saarthi.core.tracer import Tracer
from saarthi.core.transcript import MemoryStore
from tests.fake_client import tool_call

UTC = tool_call("get_time", '{"city_timezone": "UTC"}')
OP = "gen_ai.operation.name"


class AgentRunTestCase(unittest.TestCase):
    """Each test gets its own trace folder, a spy `get_time` tool, and helpers to run and inspect."""

    capture_content = True

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.tracer = Tracer(self.dir.name, capture_content=self.capture_content)
        self.tool_runs = []
        self.store = MemoryStore()   # one store per test; conversations live in it

    def get_time(self, city_timezone):
        self.tool_runs.append(city_timezone)
        return f"12:00 in {city_timezone}"

    def run_with(self, client, prompt="What time is it?", conversation=None, max_turns=5,
                 max_context_tokens=100_000, check=True):
        """Run one prompt (in `conversation`, or a new one); load its trace into self.spans;
        by default assert every guarantee held."""
        outcome = run(prompt, client=client, provider="openai", model="fake-model",
                      tools={"get_time": self.get_time}, tool_specs=[], tracer=self.tracer,
                      store=self.store, conversation_id=conversation, max_turns=max_turns,
                      max_context_tokens=max_context_tokens)
        self.spans = load_trace(self.tracer.path(outcome.trace_id))
        if check:
            self.assertEqual(check_trace(self.spans), [], "a trace assertion failed")
        return outcome

    def op(self, name):
        """The spans with this gen_ai.operation.name."""
        return [s for s in self.spans if s["attrs"].get(OP) == name]
