"""Conversations: follow-ups see the history, everything is recorded as it happens, a damaged
history is never sent, and a too-long one stops clearly."""

import unittest
from unittest import mock

from saarthi.core import loop, otlp
from saarthi.core.assertions import every_chat_was_validated
from saarthi.core.transcript import make_entry
from tests.fake_client import BrokenStream, FakeClient, RawStream, call_piece, chunk, reply, tool_call
from tests.support import AgentRunTestCase


def sent(client, request=-1):
    """The (role, text) pairs of one request the fake received."""
    return [(m["role"], m.get("content")) for m in client.requests[request]["messages"]]


class TestFollowUps(AgentRunTestCase):
    def test_the_second_prompt_is_sent_with_the_first(self):        # "My name is Biraj" / "What is my name"
        first = self.run_with(FakeClient(reply("Hello Biraj!")), prompt="My name is Biraj")
        client = FakeClient(reply("Your name is Biraj."))
        second = self.run_with(client, prompt="What is my name", conversation=first.conversation_id)
        self.assertEqual(sent(client), [("user", "My name is Biraj"), ("assistant", "Hello Biraj!"),
                                        ("user", "What is my name")])
        self.assertEqual(second.text, "Your name is Biraj.")
        self.assertEqual([e.seq for e in self.store.load(first.conversation_id)], [1, 2, 3, 4])

    def test_tool_calls_and_results_are_part_of_the_history(self):  # "Japan" / "which time is more"
        tokyo = tool_call("get_time", '{"city_timezone": "Asia/Tokyo"}', id="call_t")
        first = self.run_with(FakeClient(reply(tool_calls=[tokyo], finish_reason="tool_calls"),
                                         reply("It's 12:00 in Tokyo.")), prompt="time in Japan?")
        client = FakeClient(reply("Tokyo is ahead."))
        self.run_with(client, prompt="which time is more", conversation=first.conversation_id)
        roles = [m["role"] for m in client.requests[0]["messages"]]
        self.assertEqual(roles, ["user", "assistant", "tool", "assistant", "user"])

    def test_a_new_conversation_starts_empty(self):
        self.run_with(FakeClient(reply("Hello Biraj!")), prompt="My name is Biraj")
        client = FakeClient(reply("I don't know."))
        self.run_with(client, prompt="What is my name")              # no conversation given: a new one
        self.assertEqual(sent(client), [("user", "What is my name")])

    def test_every_span_carries_the_conversation_id(self):
        o = self.run_with(FakeClient(reply(tool_calls=[tool_call("get_time", '{"city_timezone": "UTC"}')],
                                           finish_reason="tool_calls"), reply("noon")))
        self.assertEqual({s["attrs"].get("gen_ai.conversation.id") for s in self.spans}, {o.conversation_id})

    def test_each_entry_records_the_run_that_wrote_it(self):
        o = self.run_with(FakeClient(reply("hi")))
        self.assertEqual({e.run_id for e in self.store.load(o.conversation_id)}, {o.trace_id})


class TestWhatTheModelSees(AgentRunTestCase):
    def test_a_cut_off_reply_is_kept_in_the_ledger_but_not_sent_again(self):
        first = self.run_with(FakeClient(reply("Day one: arrive at", finish_reason="length")))
        self.assertEqual(first.kind, "budget_exhausted")
        client = FakeClient(reply("Sure."))
        self.run_with(client, prompt="go on", conversation=first.conversation_id)
        self.assertEqual(sent(client), [("user", "What time is it?"), ("user", "go on")])
        kinds = [(e.kind, e.finish_reason) for e in self.store.load(first.conversation_id)]
        self.assertIn(("model_message", "length"), kinds)              # still in the ledger

    def test_a_cut_off_reply_with_tool_calls_does_not_break_the_next_prompt(self):
        cut = tool_call("get_time", '{"city_timezone": "Asia/To', id="call_cut")
        first = self.run_with(FakeClient(reply(tool_calls=[cut], finish_reason="length")))
        second = self.run_with(FakeClient(reply("ok")), prompt="try again", conversation=first.conversation_id)
        self.assertEqual(second.kind, "completed")


class TestDamagedHistory(AgentRunTestCase):
    def crash_left_history(self, conversation="c-crashed"):
        """What a crash between two tool results leaves: call_b was made, its result never written."""
        msgs = [("user_input", {"role": "user", "content": "Tokyo and London?"}),
                ("model_message", {"role": "assistant", "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {"name": "get_time", "arguments": "{}"}},
                    {"id": "call_b", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}]}),
                ("tool_result", {"role": "tool", "tool_call_id": "call_a", "content": "18:00 JST"})]
        for seq, (kind, message) in enumerate(msgs, start=1):
            self.store.append(make_entry(conversation, seq, kind, message,
                                         finish_reason="tool_calls" if kind == "model_message" else None),
                              expected_seq=seq)
        return conversation

    def test_it_is_caught_before_the_model_is_called(self):
        client = FakeClient(reply("should never be asked"))
        o = self.run_with(client, prompt="and Delhi?", conversation=self.crash_left_history())
        self.assertEqual(o.kind, "failed")
        self.assertEqual(o.reason, "invalid_transcript: rule_1_calls_match_results: call call_b (get_time) has no result")
        self.assertEqual(client.requests, [])                           # the provider was never called
        check = next(s for s in self.spans if s["name"] == "validate_transcript")
        self.assertEqual((check["status_code"], check["attrs"]["error.type"]), (otlp.STATUS_ERROR, "invalid_transcript"))

    def test_a_malformed_saved_tool_call_is_reported_as_invalid_transcript(self):
        self.store.append(make_entry("c-bad", 1, "user_input", {"role": "user", "content": "hi"}), expected_seq=1)
        self.store.append(make_entry("c-bad", 2, "model_message", {"role": "assistant", "tool_calls": [{}]},
                                     finish_reason="tool_calls"), expected_seq=2)
        client = FakeClient(reply("never"))
        o = self.run_with(client, prompt="again", conversation="c-bad")
        self.assertEqual(o.kind, "failed")
        self.assertTrue(o.reason.startswith("invalid_transcript: "), o.reason)   # not "KeyError: 'id'"
        self.assertEqual(client.requests, [])

    def test_break_it_without_the_check_the_provider_rejects_it(self):
        conversation = self.crash_left_history()
        client = FakeClient(reply("never"), strict=True)               # behaves like a real provider
        with mock.patch.object(loop, "check_history", lambda *args: ([], 0)):   # the check removed
            o = self.run_with(client, prompt="and Delhi?", conversation=conversation, check=False)
        self.assertEqual(o.kind, "failed")
        self.assertIn("400 Bad Request", o.reason)                       # a vague provider error instead
        self.assertEqual(every_chat_was_validated(self.spans),
                         ["model call (turn 1) was made without validating the history"])


class TestInterruptedRuns(AgentRunTestCase):
    """Ctrl-C mid-run: one outcome (cancelled), no traceback, and a conversation that still works."""

    def test_interrupted_during_a_tool_batch(self):
        def interrupted(city_timezone):
            raise KeyboardInterrupt
        self.get_time = interrupted
        two = [tool_call("get_time", '{"city_timezone": "UTC"}', id="call_a"),
               tool_call("get_time", '{"city_timezone": "Asia/Tokyo"}', id="call_b")]
        o = self.run_with(FakeClient(reply(tool_calls=two, finish_reason="tool_calls")))
        self.assertEqual((o.kind, o.reason), ("cancelled", "interrupted"))
        results = [e.message for e in self.store.load(o.conversation_id) if e.kind == "tool_result"]
        self.assertEqual([r["tool_call_id"] for r in results], ["call_a", "call_b"])   # every call answered
        self.assertTrue(all(r["content"].startswith("Error: cancelled") for r in results))
        # and the conversation still works afterwards, even against a strict provider
        nxt = self.run_with(FakeClient(reply("ok"), strict=True), prompt="again", conversation=o.conversation_id)
        self.assertEqual(nxt.kind, "completed")

    def test_ctrl_c_never_answers_calls_from_an_old_cut_off_reply(self):
        # 1. a reply cut off at the token limit, carrying a tool call: kept in the ledger, not shown
        cut = tool_call("get_time", '{"city_timezone": "UTC"}', id="call_cut")
        first = self.run_with(FakeClient(reply(tool_calls=[cut], finish_reason="length")))
        self.assertEqual((first.kind, first.reason), ("budget_exhausted", "truncated"))
        # 2. the next prompt is interrupted while waiting for the model
        second = self.run_with(FakeClient(KeyboardInterrupt()), prompt="again", conversation=first.conversation_id)
        self.assertEqual(second.kind, "cancelled")
        self.assertNotIn("call_cut", [e.message.get("tool_call_id") for e in self.store.load(first.conversation_id)
                                      if e.kind == "tool_result"])
        # 3. the conversation still works
        third = self.run_with(FakeClient(reply("ok"), strict=True), prompt="and now?", conversation=first.conversation_id)
        self.assertEqual(third.kind, "completed", third.reason)

    def test_interrupted_during_the_model_call(self):
        o = self.run_with(FakeClient(KeyboardInterrupt()))
        self.assertEqual((o.kind, o.reason), ("cancelled", "interrupted"))
        nxt = self.run_with(FakeClient(reply("ok"), strict=True), prompt="again", conversation=o.conversation_id)
        self.assertEqual(nxt.kind, "completed")


class TestEveryRunLeavesAValidConversation(AgentRunTestCase):
    """The guarantee itself: however a run ends (an answer, tools, a cut-off reply with or without
    tool calls, a block, an unknown stop reason, a provider error, the turn limit, Ctrl-C while
    waiting for the model or in the middle of a tool batch), the conversation it leaves behind is
    valid for the next prompt, and every run's trace passes every assertion."""

    ENDINGS = ["answer", "tools_then_answer", "cut_off_text", "cut_off_tool_call", "blocked",
               "unknown_stop", "provider_error", "turn_limit", "interrupt_model", "interrupt_tool",
               "stream_breaks_mid_tool_call", "stream_ends_without_finish", "tool_call_without_id",
               "parallel_calls_sharing_index_0"]

    def script(self, ending, rng, n):
        calls = [tool_call("get_time", '{"city_timezone": "UTC"}', id=f"call_{k}")   # IDs reused per reply
                 for k in range(rng.randint(1, 3))]
        tools = reply(tool_calls=calls, finish_reason="tool_calls")
        return {
            "answer": [reply(f"answer {n}")],
            "tools_then_answer": [tools, reply(f"answer {n}")],
            "cut_off_text": [reply("half a sente", finish_reason="length")],
            "cut_off_tool_call": [reply(tool_calls=calls, finish_reason="length")],
            "blocked": [reply(None, finish_reason="content_filter")],
            "unknown_stop": [reply("hm", finish_reason="something_new")],
            "provider_error": [ConnectionError("network down")],
            "turn_limit": [tools],
            "interrupt_model": [KeyboardInterrupt()],
            "interrupt_tool": [tools],
            "stream_breaks_mid_tool_call": [BrokenStream(tools, keep=rng.randint(1, 4))],
            "stream_ends_without_finish": [BrokenStream(tools, keep=99, error=None)],
            "tool_call_without_id": [RawStream([chunk(tool_calls=[call_piece(0, name="get_time", arguments="{}")]),
                                                chunk(finish_reason="tool_calls")])],
            "parallel_calls_sharing_index_0": [RawStream(
                [chunk(tool_calls=[call_piece(0, id=f"call_{k}", name="get_time",
                                              arguments='{"city_timezone": "UTC"}')]) for k in range(2)]
                + [chunk(finish_reason="tool_calls")]), reply(f"answer {n}")],
        }[ending]

    def test_random_sequences_of_run_endings(self):
        import random
        from saarthi.core.assertions import check_trace
        from saarthi.core.loop import run
        from saarthi.core.otlp import load_trace
        from saarthi.core.transcript import context_messages
        from saarthi.core.validator import validate
        rng = random.Random(20261210)
        for conversation_number in range(150):
            conversation = f"c-prop-{conversation_number}"
            for n in range(rng.randint(1, 6)):
                ending = rng.choice(self.ENDINGS)
                interrupt_at = rng.randint(1, 3) if ending == "interrupt_tool" else None
                calls_made = []

                def get_time(city_timezone):
                    calls_made.append(city_timezone)
                    if interrupt_at and len(calls_made) >= interrupt_at:
                        raise KeyboardInterrupt
                    return "12:00 UTC"

                script = self.script(ending, rng, n)
                client = FakeClient(*script, repeat_last=(ending == "turn_limit"))
                outcome = run(f"prompt {n}", client=client, provider="openai", model="fake-model",
                              tools={"get_time": get_time}, tool_specs=[], tracer=self.tracer,
                              store=self.store, conversation_id=conversation, max_turns=3)
                where = f"conversation {conversation_number}, run {n} ({ending})"
                problems = validate(context_messages(self.store.load(conversation)), self.store.load(conversation))
                self.assertEqual(problems, [], f"{where} left an invalid conversation")
                self.assertEqual(check_trace(load_trace(self.tracer.path(outcome.trace_id))), [], where)


class TestSizeGuard(AgentRunTestCase):
    def test_a_too_long_conversation_is_not_sent(self):
        client = FakeClient(reply("never"))
        o = self.run_with(client, prompt="x" * 4000, max_context_tokens=500)
        self.assertEqual((o.kind, o.reason), ("budget_exhausted", "context_full"))
        self.assertEqual(client.requests, [])
        check = next(s for s in self.spans if s["name"] == "validate_transcript")
        self.assertGreater(check["attrs"]["saarthi.context.estimated_tokens"], 500)

    def test_the_estimate_grows_with_the_conversation(self):
        first = self.run_with(FakeClient(reply("Hello Biraj!")), prompt="My name is Biraj")
        size_1 = next(s for s in self.spans if s["name"].startswith("chat"))["attrs"]["saarthi.context.estimated_tokens"]
        self.run_with(FakeClient(reply("Biraj.")), prompt="What is my name", conversation=first.conversation_id)
        size_2 = next(s for s in self.spans if s["name"].startswith("chat"))["attrs"]["saarthi.context.estimated_tokens"]
        self.assertGreater(size_2, size_1)


if __name__ == "__main__":
    unittest.main()
