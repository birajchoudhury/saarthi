"""Streams that break off: an incomplete reply is never acted on, and the conversation stays usable."""

import unittest

from saarthi.core.loop import interpret
from saarthi.core.otlp import STATUS_ERROR
from saarthi.core.reply import Reply, ToolCall
from tests.fake_client import BrokenStream, FakeClient, reply, tool_call
from tests.support import AgentRunTestCase

TOKYO = tool_call("get_time", '{"city_timezone": "Asia/Tokyo"}', id="call_t")


class TestIncompleteStreams(AgentRunTestCase):
    def chat_span(self):
        return next(s for s in self.spans if s["attrs"].get("gen_ai.operation.name") == "chat")

    def test_cut_off_in_the_middle_of_a_tool_call_never_runs_the_tool(self):
        broken = BrokenStream(reply(tool_calls=[TOKYO], finish_reason="tool_calls"), keep=3)
        o = self.run_with(FakeClient(broken, chunk_size=4))
        self.assertEqual(o.kind, "failed")
        self.assertEqual(o.reason, "stream_incomplete: ConnectionResetError: connection reset by peer")
        self.assertEqual(self.tool_runs, [])                                 # never acted on
        chat = self.chat_span()
        self.assertEqual((chat["attrs"]["saarthi.stream.complete"], chat["attrs"]["error.type"]), (False, "stream_incomplete"))
        self.assertEqual(chat["status_code"], STATUS_ERROR)
        # in the ledger, without a finish reason, so the model never sees it again
        saved = [e for e in self.store.load(o.conversation_id) if e.kind == "model_message"]
        self.assertEqual([e.finish_reason for e in saved], [None])
        nxt = self.run_with(FakeClient(reply("ok"), strict=True), prompt="again", conversation=o.conversation_id)
        self.assertEqual(nxt.kind, "completed")

    def test_cut_off_in_the_middle_of_text_keeps_the_partial_text(self):
        broken = BrokenStream(reply("It's 18:00 in Tokyo right now."), keep=3)
        o = self.run_with(FakeClient(broken, chunk_size=5), check=False)
        self.assertEqual(o.kind, "failed")
        self.assertTrue(o.text and "It's" in o.text)                         # what arrived is kept…
        self.assertFalse(o.text.endswith("now."))                           # …but it's only part of it

    def test_a_stream_that_ends_without_a_finish_reason_is_incomplete(self):
        quiet = BrokenStream(reply(tool_calls=[TOKYO], finish_reason="tool_calls"), keep=99, error=None)
        o = self.run_with(FakeClient(quiet))
        self.assertEqual(o.reason, "stream_incomplete: the stream ended without a finish reason")
        self.assertEqual(self.tool_runs, [])

    def test_an_error_after_the_finish_reason_only_loses_the_usage(self):
        late = BrokenStream(reply("It's 18:00 in Tokyo."), keep="all")
        o = self.run_with(FakeClient(late))
        self.assertEqual((o.kind, o.text), ("completed", "It's 18:00 in Tokyo."))
        chat = self.chat_span()
        self.assertTrue(chat["attrs"]["saarthi.stream.complete"])
        self.assertIn("ConnectionResetError", chat["attrs"]["saarthi.stream.error_after_finish"])

    def test_ctrl_c_in_the_middle_of_a_stream_is_cancelled(self):
        interrupted = BrokenStream(reply(tool_calls=[TOKYO], finish_reason="tool_calls"), keep=2, error=KeyboardInterrupt())
        o = self.run_with(FakeClient(interrupted))
        self.assertEqual(o.kind, "cancelled")
        self.assertEqual(self.tool_runs, [])
        nxt = self.run_with(FakeClient(reply("ok"), strict=True), prompt="again", conversation=o.conversation_id)
        self.assertEqual(nxt.kind, "completed")


class TestStreamStatistics(AgentRunTestCase):
    def test_chunk_count_and_time_to_first_token_are_on_the_chat_span(self):
        self.run_with(FakeClient(reply("It's 18:00 in Tokyo."), chunk_size=5))
        chat = next(s for s in self.spans if s["attrs"].get("gen_ai.operation.name") == "chat")
        a = chat["attrs"]
        self.assertEqual(a["saarthi.stream.chunks"], 1 + 4 + 1 + 1)      # role, 4 text pieces, finish, usage
        self.assertTrue(a["saarthi.stream.complete"])
        duration_ms = (chat["end_ns"] - chat["start_ns"]) / 1e6
        self.assertGreaterEqual(a["saarthi.stream.time_to_first_token_ms"], 0)
        self.assertLessEqual(a["saarthi.stream.time_to_first_token_ms"], duration_ms)

    def test_no_first_token_when_nothing_of_the_reply_arrived(self):
        self.run_with(FakeClient(BrokenStream(reply("hello"), keep=0)))
        chat = next(s for s in self.spans if s["attrs"].get("gen_ai.operation.name") == "chat")
        self.assertNotIn("saarthi.stream.time_to_first_token_ms", chat["attrs"])   # None values aren't recorded


class TestTheAssertionCatchesIt(AgentRunTestCase):
    """Break it: put back a rule that acts on tool calls whatever the stream did."""

    def test_running_a_tool_from_an_unfinished_stream_is_caught(self):
        from unittest import mock
        from saarthi.core import loop
        from saarthi.core.assertions import no_tool_from_incomplete_stream
        from saarthi.core.loop import Decision

        def naive_interpret(r):                       # "tool calls present" is all that counts
            return Decision("tools" if r.tool_calls else "answer", r.finish_reason)

        quiet = BrokenStream(reply(tool_calls=[TOKYO], finish_reason="tool_calls"), keep=99, error=None)
        with mock.patch.object(loop, "interpret", naive_interpret):
            self.run_with(FakeClient(quiet, reply("done")), check=False)
        self.assertEqual(self.tool_runs, ["Asia/Tokyo"])                    # the unsafe call really ran
        self.assertEqual(no_tool_from_incomplete_stream(self.spans),
                         ["tool 'get_time' ran from a reply whose stream never finished"])


class TestInterpretIncomplete(unittest.TestCase):
    def test_incomplete_wins_over_tool_calls(self):
        r = Reply(None, (ToolCall("a", "get_time", "{}"),), "tool_calls", incomplete="ConnectionResetError: …")
        self.assertEqual(interpret(r).kind, "incomplete")


if __name__ == "__main__":
    unittest.main()
