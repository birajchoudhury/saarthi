"""Streaming in the loop: the same results as without streaming, with the text shown as it arrives."""

import io
import unittest

from saarthi.__main__ import LivePrinter
from saarthi.core.loop import run
from tests.fake_client import FakeClient, reply, tool_call
from tests.support import AgentRunTestCase

TOKYO = tool_call("get_time", '{"city_timezone": "Asia/Tokyo"}', id="call_t")


def script():
    return [reply("Let me check. ", tool_calls=[TOKYO], finish_reason="tool_calls"), reply("It's 12:00 in Tokyo.")]


class TestStreamingInTheLoop(AgentRunTestCase):
    def run_mode(self, stream, chunk_size=3, on_text=None):
        client = FakeClient(*script(), chunk_size=chunk_size)
        o = run("time in Tokyo?", client=client, provider="openai", model="fake-model",
                tools={"get_time": self.get_time}, tool_specs=[], tracer=self.tracer, store=self.store,
                stream=stream, on_text=on_text)
        return o, client, [e.message for e in self.store.load(o.conversation_id)]

    def test_streamed_and_not_streamed_give_the_same_outcome_and_transcript(self):
        plain, _, plain_messages = self.run_mode(stream=False)
        for size in (1, 4, 50):
            with self.subTest(chunk_size=size):
                streamed, _, streamed_messages = self.run_mode(stream=True, chunk_size=size)
                self.assertEqual((streamed.kind, streamed.text, streamed.turns), (plain.kind, plain.text, plain.turns))
                self.assertEqual(streamed_messages, plain_messages)

    def test_each_piece_of_text_is_handed_over_as_it_arrives(self):
        pieces = []
        o, _, _ = self.run_mode(stream=True, chunk_size=4, on_text=pieces.append)
        self.assertEqual("".join(pieces), "Let me check. It's 12:00 in Tokyo.")
        self.assertGreater(len(pieces), 5)                     # many small pieces, not one at the end
        self.assertEqual(o.text, "It's 12:00 in Tokyo.")

    def test_the_request_asks_for_a_stream_and_for_usage(self):
        _, client, _ = self.run_mode(stream=True)
        self.assertTrue(client.requests[0]["stream"])
        self.assertEqual(client.requests[0]["stream_options"], {"include_usage": True})

    def test_streamed_usage_is_counted(self):
        o, _, _ = self.run_mode(stream=True)
        agent = next(s for s in self.spans_of(o) if s["attrs"].get("gen_ai.operation.name") == "invoke_agent")
        self.assertEqual(agent["attrs"]["gen_ai.usage.input_tokens"], 20)    # 10 + 10, from the usage chunks
        self.assertTrue(all(s["attrs"]["saarthi.stream"] for s in self.spans_of(o)
                            if s["attrs"].get("gen_ai.operation.name") == "chat"))

    def spans_of(self, outcome):
        from saarthi.core.otlp import load_trace
        return load_trace(self.tracer.path(outcome.trace_id))


class TestLivePrinter(unittest.TestCase):
    def test_prefix_once_then_pieces_then_a_clean_line_end(self):
        out = io.StringIO()
        p = LivePrinter(out)
        for piece in ("It's ", "12:00", " in Tokyo."):
            p(piece)
        p.end_line()
        p.end_line()                                           # a second call adds nothing
        self.assertEqual(out.getvalue(), "Assistant: It's 12:00 in Tokyo.\n")
        self.assertTrue(p.printed)


if __name__ == "__main__":
    unittest.main()
