"""Every run ends with exactly one Outcome: the right kind for each way a run can end."""

import unittest

from saarthi.core import otlp
from saarthi.core.outcome import Outcome
from tests.fake_client import FakeClient, reply
from tests.support import UTC, AgentRunTestCase


class TestRunOutcomes(AgentRunTestCase):
    def test_plain_answer_completes(self):
        o = self.run_with(FakeClient(reply("Hello.")))
        self.assertEqual((o.kind, o.text, o.turns), ("completed", "Hello.", 1))

    def test_tool_then_answer_completes(self):
        client = FakeClient(reply(tool_calls=[UTC], finish_reason="tool_calls"), reply("It is noon."))
        o = self.run_with(client)
        self.assertEqual((o.kind, o.text, o.turns), ("completed", "It is noon.", 2))
        self.assertEqual(self.tool_runs, ["UTC"])
        self.assertEqual(client.requests[1]["messages"][-1],
                         {"role": "tool", "tool_call_id": UTC.id, "content": "12:00 in UTC"})

    def test_cut_off_text_is_not_an_answer(self):
        o = self.run_with(FakeClient(reply("Day one: arrive at Narita, then take the", finish_reason="length")))
        self.assertEqual((o.kind, o.reason), ("budget_exhausted", "truncated"))
        self.assertEqual(o.text, "Day one: arrive at Narita, then take the")  # kept, but not as an answer
        self.assertFalse(o.completed)

    def test_cut_off_tool_call_never_runs_even_if_its_json_parses(self):
        # The dangerous case: the cut left valid JSON, so only the stop reason can catch it.
        o = self.run_with(FakeClient(reply(tool_calls=[UTC], finish_reason="length")))
        self.assertEqual((o.kind, o.reason), ("budget_exhausted", "truncated"))
        self.assertEqual(self.tool_runs, [])

    def test_blocked_reply_is_refused(self):
        o = self.run_with(FakeClient(reply(None, finish_reason="content_filter")))
        self.assertEqual((o.kind, o.reason), ("refused", "content_filter"))

    def test_unknown_stop_reason_fails_with_the_raw_value(self):
        o = self.run_with(FakeClient(reply("hm", finish_reason="something_new")))
        self.assertEqual(o.kind, "failed")
        self.assertIn("something_new", o.reason)
        agent = self.op("invoke_agent")[0]
        self.assertEqual((agent["status_code"], agent["attrs"]["error.type"]),
                         (otlp.STATUS_ERROR, "unexpected_finish_reason"))

    def test_turn_limit_is_budget_exhausted(self):
        o = self.run_with(FakeClient(reply(tool_calls=[UTC], finish_reason="tool_calls"), repeat_last=True),
                          max_turns=3)
        self.assertEqual((o.kind, o.reason, o.turns), ("budget_exhausted", "max_turns", 3))
        self.assertEqual(len(self.tool_runs), 3)

    def test_provider_error_fails_instead_of_crashing(self):
        o = self.run_with(FakeClient(ConnectionError("network down")))
        self.assertEqual(o.kind, "failed")
        self.assertIn("ConnectionError: network down", o.reason)
        for span in self.op("invoke_agent") + self.op("chat"):
            self.assertEqual(span["status_code"], otlp.STATUS_ERROR)
            self.assertEqual(span["attrs"]["error.type"], "ConnectionError")
            self.assertEqual(span["status_message"], "network down")

    def test_each_run_gets_its_own_trace(self):
        a = self.run_with(FakeClient(reply("one")))
        b = self.run_with(FakeClient(reply("two")))
        self.assertNotEqual(a.trace_id, b.trace_id)


class TestOutcomeType(unittest.TestCase):
    def test_error_type_never_fails_even_without_a_reason(self):
        from saarthi.core.loop import error_type
        self.assertEqual(error_type("invalid_transcript: rule_1_calls_match_results: …"), "invalid_transcript")
        self.assertEqual(error_type("context_full"), "context_full")
        for missing in (None, "", ":"):
            with self.subTest(reason=missing):
                self.assertEqual(error_type(missing), "failed")

    def test_rejects_unknown_kinds(self):
        with self.assertRaises(ValueError):
            Outcome("finished")


if __name__ == "__main__":
    unittest.main()
