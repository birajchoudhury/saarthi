"""Hand-built streams that real servers can produce: each must be handled without acting wrongly,
misreporting what happened, or leaving the conversation (or the connection) broken."""

import unittest
from unittest import mock

from saarthi.core import reply as reply_module
from saarthi.core.loop import run
from tests.fake_client import FakeClient, RawStream, call_piece, chunk, reply
from tests.support import AgentRunTestCase


def finished_calls(*pieces):
    """A stream whose tool calls are these pieces, then a finish reason of tool_calls."""
    return RawStream([chunk(tool_calls=[p]) for p in pieces] + [chunk(finish_reason="tool_calls")])


class TestMalformedToolCalls(AgentRunTestCase):
    def check_never_acted_on_and_conversation_survives(self, o, problem):
        self.assertEqual(o.kind, "failed")
        self.assertEqual(o.reason, f"malformed_reply: {problem}")
        self.assertEqual(self.tool_runs, [])                                  # nothing ran
        nxt = self.run_with(FakeClient(reply("ok"), strict=True), prompt="again", conversation=o.conversation_id)
        self.assertEqual(nxt.kind, "completed", nxt.reason)                   # and the next prompt works

    def test_a_streamed_tool_call_without_an_id_never_runs(self):
        o = self.run_with(FakeClient(finished_calls(call_piece(0, name="get_time", arguments='{"city_timezone": "UTC"}'))))
        self.check_never_acted_on_and_conversation_survives(o, "tool call 1 has no id")

    def test_a_streamed_tool_call_without_a_name_never_runs(self):
        o = self.run_with(FakeClient(finished_calls(call_piece(0, id="c1", arguments='{"city_timezone": "UTC"}'))))
        self.check_never_acted_on_and_conversation_survives(o, "tool call c1 has no name")

    def test_a_non_streamed_tool_call_without_an_id_never_runs_either(self):
        from tests.fake_client import tool_call
        bad = tool_call("get_time", '{"city_timezone": "UTC"}', id=None)
        bad.id = None
        client = FakeClient(reply(tool_calls=[bad], finish_reason="tool_calls"))
        o = run("q", client=client, provider="openai", model="fake-model", tools={"get_time": self.get_time},
                tool_specs=[], tracer=self.tracer, store=self.store, stream=False)
        self.check_never_acted_on_and_conversation_survives(o, "tool call 1 has no id")


    def test_two_calls_with_the_same_id_in_one_reply_never_run(self):
        stream = finished_calls(call_piece(0, id="d", name="get_time", arguments='{"city_timezone": "UTC"}'),
                                call_piece(1, id="d", name="get_time", arguments='{"city_timezone": "Asia/Tokyo"}'))
        o = self.run_with(FakeClient(stream))
        self.check_never_acted_on_and_conversation_survives(o, "tool call id d appears twice in one reply")


class TestEmptyReplies(AgentRunTestCase):
    def test_a_reply_that_finishes_with_nothing_in_it_is_not_kept_in_the_context(self):
        for stream in (RawStream([chunk(finish_reason="stop")]),
                       RawStream([chunk(content=""), chunk(content="   "), chunk(finish_reason="stop")])):
            with self.subTest(chunks=len(stream._chunks)):
                o = self.run_with(FakeClient(stream))
                self.assertEqual((o.kind, o.reason), ("failed", "empty_reply: the model finished without saying anything"))
                nxt = self.run_with(FakeClient(reply("ok"), strict=True), prompt="again", conversation=o.conversation_id)
                self.assertEqual(nxt.kind, "completed", nxt.reason)


class TestChunksWithoutAnIndex(AgentRunTestCase):
    def test_tool_call_pieces_without_an_index_are_assembled(self):
        def piece(**kw):
            p = call_piece(0, **kw)
            del p.index                                                     # some servers leave it out
            return p
        stream = finished_calls(piece(id="a", name="get_time", arguments='{"city_'), piece(arguments='timezone": "UTC"}'))
        o = self.run_with(FakeClient(stream, reply("done")))
        self.assertEqual((o.kind, self.tool_runs), ("completed", ["UTC"]))

    def test_a_mix_of_missing_and_real_indexes_does_not_crash(self):
        bare = call_piece(0, id="a", name="get_time", arguments='{"city_timezone": "UTC"}')
        del bare.index
        stream = finished_calls(bare, call_piece(1, id="b", name="get_time", arguments='{"city_timezone": "Asia/Tokyo"}'))
        o = self.run_with(FakeClient(stream, reply("done")))
        self.assertEqual(o.kind, "completed", o.reason)
        self.assertEqual(sorted(self.tool_runs), ["Asia/Tokyo", "UTC"])


class TestHintsAreShown(unittest.TestCase):
    def test_each_failure_that_ask_again_fixes_prints_its_hint(self):
        import contextlib, io, tempfile
        from saarthi.__main__ import HINTS, show
        from saarthi.core.outcome import Outcome
        from saarthi.core.tracer import Tracer
        tracer = Tracer(tempfile.mkdtemp())
        for reason, hint in HINTS.items():
            with self.subTest(reason=reason):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), mock.patch("saarthi.__main__.load_trace", return_value=[]):
                    show(Outcome("failed", reason=f"{reason}: details", trace_id="t"), tracer)
                self.assertIn(hint, out.getvalue())


class TestParallelCallsSharingAnIndex(AgentRunTestCase):
    def test_each_new_id_starts_a_new_call_even_at_the_same_index(self):
        stream = finished_calls(call_piece(0, id="a", name="get_time", arguments='{"city_timezone": "UTC"}'),
                                call_piece(0, id="b", name="get_time", arguments='{"city_timezone": "Asia/Tokyo"}'))
        o = self.run_with(FakeClient(stream, reply("done")))
        self.assertEqual(o.kind, "completed")
        self.assertEqual(self.tool_runs, ["UTC", "Asia/Tokyo"])

    def test_pieces_without_an_id_still_continue_the_current_call(self):
        stream = finished_calls(call_piece(0, id="a", name="get_time", arguments='{"city_'),
                                call_piece(0, arguments='timezone": "UTC"}'),
                                call_piece(0, id="a", arguments=""))           # the same id again: same call
        o = self.run_with(FakeClient(stream, reply("done")))
        self.assertEqual((o.kind, self.tool_runs), ("completed", ["UTC"]))


class TestErrorsThatAreNotStreamErrors(AgentRunTestCase):
    def test_an_error_while_showing_text_is_reported_as_itself(self):
        def broken_pipe(text):
            raise BrokenPipeError("output closed")
        client = FakeClient(reply("Hello there."))
        o = run("q", client=client, provider="openai", model="fake-model", tools={}, tool_specs=[],
                tracer=self.tracer, store=self.store, on_text=broken_pipe)
        self.assertEqual(o.kind, "failed")
        self.assertTrue(o.reason.startswith("BrokenPipeError"), o.reason)    # not "stream_incomplete"

    def test_a_bug_in_the_assembler_is_reported_as_itself(self):
        with mock.patch.object(reply_module.ReplyAssembler, "feed", side_effect=ValueError("a bug")):
            o = self.run_with(FakeClient(reply("Hello.")))
        self.assertEqual((o.kind, o.reason), ("failed", "ValueError: a bug"))


class TestStreamsAreClosed(AgentRunTestCase):
    def test_closed_after_a_normal_end(self):
        stream = RawStream([chunk(content="hi"), chunk(finish_reason="stop")])
        self.run_with(FakeClient(stream))
        self.assertTrue(stream.closed)

    def test_closed_after_breaking_off(self):
        stream = RawStream([chunk(content="hi")], error=ConnectionResetError("reset"))
        o = self.run_with(FakeClient(stream))
        self.assertTrue(o.reason.startswith("stream_incomplete"))
        self.assertTrue(stream.closed)

    def test_closed_after_ctrl_c(self):
        stream = RawStream([chunk(content="hi")], error=KeyboardInterrupt())
        o = self.run_with(FakeClient(stream))
        self.assertEqual(o.kind, "cancelled")
        self.assertTrue(stream.closed)

    def test_closed_after_an_error_while_showing_text(self):
        def broken_pipe(text):
            raise BrokenPipeError("output closed")
        stream = RawStream([chunk(content="hi"), chunk(finish_reason="stop")])
        run("q", client=FakeClient(stream), provider="openai", model="fake-model", tools={}, tool_specs=[],
            tracer=self.tracer, store=self.store, on_text=broken_pipe)
        self.assertTrue(stream.closed)


class TestRandomStreams(AgentRunTestCase):
    """The guarantee, against streams of any shape a server might send: whatever arrives, the run
    ends with one outcome, every trace assertion holds, and the conversation stays valid."""

    def random_stream(self, rng):
        ids, names = ["a", "b", "d", None, ""], ["get_time", None, ""]
        chunks = []
        for _ in range(rng.randint(0, 8)):
            kind = rng.random()
            if kind < 0.35:
                chunks.append(chunk(content=rng.choice(["It's ", "noon", "", None, "नमस्ते "])))
            elif kind < 0.8:
                piece = call_piece(rng.choice([0, 0, 1, 2]), id=rng.choice(ids), name=rng.choice(names),
                                   arguments=rng.choice(['{"city_timezone": "UTC"}', '{"city_', 'timezone": "UTC"}',
                                                         "", None, "{bad json"]))
                if rng.random() < 0.2:
                    del piece.index                                           # some servers leave it out
                chunks.append(chunk(tool_calls=[piece]))
            else:
                chunks.append(chunk(usage=(rng.randint(1, 50), rng.randint(1, 20))))
        finish = rng.choice([None, "stop", "tool_calls", "tool_calls", "length", "content_filter", "weird"])
        if finish:
            chunks.append(chunk(finish_reason=finish))
        error = rng.choice([None, None, None, ConnectionResetError("reset"), KeyboardInterrupt()])
        return RawStream(chunks, error=error)

    def test_streams_of_any_shape_never_break_a_conversation(self):
        import random
        from saarthi.core.assertions import check_trace
        from saarthi.core.otlp import load_trace
        from saarthi.core.outcome import KINDS
        from saarthi.core.transcript import context_messages
        from saarthi.core.validator import validate
        rng = random.Random(20261211)
        for case in range(400):
            conversation = f"c-random-{case % 40}"                            # 40 conversations, ~10 runs each
            stream = self.random_stream(rng)
            o = run(f"prompt {case}", client=FakeClient(stream, reply("ok"), repeat_last=True), provider="openai",
                    model="fake-model", tools={"get_time": self.get_time}, tool_specs=[], tracer=self.tracer,
                    store=self.store, conversation_id=conversation, max_turns=3)
            where = f"case {case}: {o.kind} {o.reason}"
            self.assertIn(o.kind, KINDS, where)
            entries = self.store.load(conversation)
            self.assertEqual(validate(context_messages(entries), entries), [], where)
            self.assertEqual(check_trace(load_trace(self.tracer.path(o.trace_id))), [], where)
            self.assertTrue(stream.closed, where)


if __name__ == "__main__":
    unittest.main()
