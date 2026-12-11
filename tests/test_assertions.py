"""Trace assertions: switch a safeguard off and they must notice; they also run on other agents' traces."""

import unittest
from unittest import mock

from saarthi.core import loop, otlp
from saarthi.core.assertions import (every_chat_was_validated, exactly_one_outcome,
                                     no_tool_from_truncated_reply)
from saarthi.core.loop import Decision
from tests.fake_client import FakeClient, reply
from tests.support import OP, UTC, AgentRunTestCase


class TestAssertionsCatchBrokenGuarantees(AgentRunTestCase):
    def test_trusting_tool_calls_alone_runs_a_cut_off_call_and_is_caught(self):
        def naive_interpret(reply):  # the naive rule: "tool calls present" is all that counts
            return Decision("tools" if reply.tool_calls else "answer", reply.finish_reason)

        client = FakeClient(reply(tool_calls=[UTC], finish_reason="length"), reply("done"))
        with mock.patch.object(loop, "interpret", naive_interpret):
            self.run_with(client, check=False)
        self.assertEqual(self.tool_runs, ["UTC"])  # the unsafe tool call really ran
        self.assertEqual(len(no_tool_from_truncated_reply(self.spans)), 1)

    def test_a_run_without_an_outcome_is_caught(self):
        self.run_with(FakeClient(reply("Hello.")))
        for s in self.spans:
            s["attrs"].pop("saarthi.outcome.kind", None)
        self.assertIn("without a known outcome", exactly_one_outcome(self.spans)[0])

    def test_a_missing_agent_span_is_caught(self):
        self.run_with(FakeClient(reply("Hello.")))
        others = [s for s in self.spans if s["attrs"].get(OP) != "invoke_agent"]
        self.assertIn("exactly one root invoke_agent span", exactly_one_outcome(others)[0])


    def test_a_model_call_after_a_failed_validation_is_caught(self):
        self.run_with(FakeClient(reply("Hello.")))
        check = next(s for s in self.spans if s["name"] == "validate_transcript")
        check["status_code"] = otlp.STATUS_ERROR                     # as if it failed, yet the call went ahead
        self.assertEqual(every_chat_was_validated(self.spans),
                         ["model call (turn 1) was made after the history failed validation"])

    def test_a_model_call_without_any_validation_is_caught(self):
        self.run_with(FakeClient(reply("Hello.")))
        without = [s for s in self.spans if s["name"] != "validate_transcript"]
        self.assertEqual(every_chat_was_validated(without),
                         ["model call (turn 1) was made without validating the history"])

class TestAssertionsOnOtherAgentsTraces(unittest.TestCase):
    """A trace from another agent: standard names only, no saarthi.* attributes, no span links."""

    def foreign_trace(self, finish_reason):
        def span(span_id, name, op, start, end, extra=()):
            attrs = [{"key": "gen_ai.operation.name", "value": {"stringValue": op}}, *extra]
            return {"traceId": "AB" * 16, "spanId": span_id, "parentSpanId": "0000000000000001",
                    "name": name, "kind": 1, "startTimeUnixNano": str(start),
                    "endTimeUnixNano": str(end), "attributes": attrs}
        reasons = {"key": "gen_ai.response.finish_reasons",
                   "value": {"arrayValue": {"values": [{"stringValue": finish_reason}]}}}
        spans = [span("00000000000000a1", "chat some-model", "chat", 100, 200, [reasons]),
                 span("00000000000000a2", "execute_tool send_email", "execute_tool", 210, 300,
                      [{"key": "gen_ai.tool.name", "value": {"stringValue": "send_email"}}])]
        return otlp.decode_traces_data({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]})

    def test_a_normal_tool_call_passes(self):
        self.assertEqual(no_tool_from_truncated_reply(self.foreign_trace("tool_calls")), [])

    def test_a_tool_after_a_failed_call_with_no_finish_reason_is_caught(self):
        from saarthi.core.assertions import no_tool_from_incomplete_stream
        spans = self.foreign_trace("tool_calls")
        chat = next(s for s in spans if s["attrs"].get("gen_ai.operation.name") == "chat")
        self.assertEqual(no_tool_from_incomplete_stream(spans), [])          # finished normally: fine
        chat["attrs"].pop("gen_ai.response.finish_reasons")
        chat["status_code"] = otlp.STATUS_ERROR                             # how a broken stream looks elsewhere
        self.assertEqual(no_tool_from_incomplete_stream(spans),
                         ["tool 'send_email' ran from a reply whose stream never finished"])

    def test_a_cut_off_tool_call_is_caught(self):
        problems = no_tool_from_truncated_reply(self.foreign_trace("length"))
        self.assertEqual(problems, ["tool 'send_email' ran from a reply cut off by the token limit"])


if __name__ == "__main__":
    unittest.main()
