"""Tracing: spans follow the OpenTelemetry GenAI conventions and are written as OTLP JSON Lines."""

import json
import unittest
from pathlib import Path

from saarthi.core import otlp
from tests.fake_client import FakeClient, reply
from tests.support import UTC, AgentRunTestCase


class TestSpans(AgentRunTestCase):
    def test_names_kinds_and_tree_follow_the_genai_conventions(self):
        client = FakeClient(reply(tool_calls=[UTC], finish_reason="tool_calls"), reply("It is noon."))
        o = self.run_with(client)
        by_name = sorted((s["name"], s["kind"]) for s in self.spans)
        self.assertEqual(by_name, [("chat fake-model", otlp.KIND_CLIENT), ("chat fake-model", otlp.KIND_CLIENT),
                                   ("execute_tool get_time", otlp.KIND_INTERNAL),
                                   ("invoke_agent saarthi", otlp.KIND_INTERNAL),
                                   ("validate_transcript", otlp.KIND_INTERNAL),
                                   ("validate_transcript", otlp.KIND_INTERNAL)])
        agent = self.op("invoke_agent")[0]
        self.assertIsNone(agent["parent_id"])
        for s in self.spans:
            self.assertEqual(s["trace_id"], o.trace_id)
            self.assertEqual(s["resource"]["service.name"], "saarthi")
            if s is not agent:  # validation, chat and execute_tool spans are siblings under the agent span
                self.assertEqual(s["parent_id"], agent["span_id"])

    def test_tool_span_links_to_the_chat_span_that_requested_it(self):
        self.run_with(FakeClient(reply(tool_calls=[UTC], finish_reason="tool_calls"), reply("ok")))
        chat1 = next(s for s in self.op("chat") if s["attrs"]["saarthi.turn"] == 1)
        tool = self.op("execute_tool")[0]
        self.assertEqual(tool["links"][0]["span_id"], chat1["span_id"])
        self.assertEqual(tool["attrs"]["gen_ai.tool.call.id"], UTC.id)

    def test_chat_and_agent_attributes(self):
        self.run_with(FakeClient(reply(tool_calls=[UTC], finish_reason="tool_calls"), reply("ok")))
        chat1 = next(s for s in self.op("chat") if s["attrs"]["saarthi.turn"] == 1)
        self.assertEqual(chat1["attrs"]["gen_ai.response.finish_reasons"], ["tool_calls"])
        self.assertEqual(chat1["attrs"]["gen_ai.provider.name"], "openai")
        agent = self.op("invoke_agent")[0]
        self.assertEqual(agent["attrs"]["gen_ai.usage.input_tokens"], 20)  # summed over both calls
        self.assertEqual(agent["attrs"]["saarthi.outcome.kind"], "completed")


class TestWireFormat(AgentRunTestCase):
    def test_lines_are_otlp_json(self):
        o = self.run_with(FakeClient(reply("Hello.")))
        lines = Path(self.tracer.path(o.trace_id)).read_text().splitlines()
        spans = [json.loads(line)["resourceSpans"][0]["scopeSpans"][0]["spans"][0] for line in lines]
        span = next(s for s in spans if s["name"].startswith("chat"))
        self.assertEqual(len(span["traceId"]), 32)
        self.assertEqual(len(span["spanId"]), 16)
        self.assertIsInstance(span["startTimeUnixNano"], str)  # 64-bit integers as strings
        self.assertIsInstance(span["kind"], int)               # enums as integers
        self.assertNotIn("status", span)                       # success leaves status UNSET
        turn = next(a for a in span["attributes"] if a["key"] == "saarthi.turn")
        self.assertEqual(turn["value"], {"intValue": "1"})

    def test_values_round_trip(self):
        attrs = {"s": "x", "i": 7, "b": True, "f": 1.5, "l": ["a", "b"], "d": {"k": 1}}
        self.assertEqual(otlp.from_key_values(otlp.key_values(attrs)), attrs)


class TestContentCapture(AgentRunTestCase):
    def test_tool_content_is_recorded_when_opted_in(self):
        self.run_with(FakeClient(reply(tool_calls=[UTC], finish_reason="tool_calls"), reply("ok")))
        self.assertEqual(self.op("execute_tool")[0]["attrs"]["gen_ai.tool.call.result"], "12:00 in UTC")


class TestContentCaptureOff(AgentRunTestCase):
    capture_content = False

    def test_no_arguments_or_results_by_default(self):
        self.run_with(FakeClient(reply(tool_calls=[UTC], finish_reason="tool_calls"), reply("ok")))
        attrs = self.op("execute_tool")[0]["attrs"]
        self.assertNotIn("gen_ai.tool.call.arguments", attrs)
        self.assertNotIn("gen_ai.tool.call.result", attrs)


if __name__ == "__main__":
    unittest.main()
