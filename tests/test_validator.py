"""The validator's rules (D05 §3.5): each rule with a history that passes and histories that fail."""

import unittest

from saarthi.core.transcript import make_entry
from saarthi.core.validator import (rule_1_calls_match_results, rule_2_each_result_once,
                                    rule_3_batch_whole, rule_7_role_order, rule_8_seq_contiguous,
                                    validate)


def user(text="hi"):
    return {"role": "user", "content": text}


def answer(text="ok"):
    return {"role": "assistant", "content": text}


def calls(*ids):
    return {"role": "assistant", "tool_calls": [
        {"id": i, "type": "function", "function": {"name": "get_time", "arguments": "{}"}} for i in ids]}


def result(call_id, text="18:00"):
    return {"role": "tool", "tool_call_id": call_id, "content": text}


GOOD = [user("Tokyo and London?"), calls("a", "b"), result("a"), result("b"), answer("18:00 and 09:00"),
        user("thanks")]


class TestRule1CallsMatchResults(unittest.TestCase):
    def test_passes(self):
        self.assertEqual(rule_1_calls_match_results(GOOD), [])

    def test_a_call_without_its_result(self):        # what a crash mid-batch leaves behind
        history = [user(), calls("a", "b"), result("a"), user("and Delhi?")]
        self.assertEqual(rule_1_calls_match_results(history), ["call b (get_time) has no result"])

    def test_a_result_for_a_call_never_made(self):
        self.assertEqual(rule_1_calls_match_results([user(), result("z")]),
                         ["tool result for z answers no call"])


class TestRule2EachResultOnce(unittest.TestCase):
    def test_passes(self):
        self.assertEqual(rule_2_each_result_once(GOOD), [])

    def test_two_results_for_one_call(self):          # a "cancelled" placeholder, then the real result
        history = [user(), calls("a"), result("a", "cancelled"), result("a", "sent")]
        self.assertEqual(rule_2_each_result_once(history), ["call a has more than one result"])


class TestToolCallIdsAcrossTurns(unittest.TestCase):
    def test_the_same_id_reused_in_a_later_reply_is_fine(self):   # some servers number calls per reply: call_0
        history = [user("Tokyo?"), calls("call_0"), result("call_0"), answer("18:00"),
                   user("London?"), calls("call_0"), result("call_0"), answer("09:00")]
        self.assertEqual(validate(history), [])

    def test_the_same_id_twice_in_one_reply_is_a_violation(self):
        found = validate([user(), calls("a", "a"), result("a")])
        self.assertIn("rule_2_each_result_once: call a appears twice in one reply", [str(v) for v in found])

    def test_a_missing_result_is_not_hidden_by_a_later_reuse_of_the_id(self):
        history = [user(), calls("call_0"), user("and?"), calls("call_0"), result("call_0")]
        problems = [str(v) for v in validate(history)]
        self.assertIn("rule_1_calls_match_results: call call_0 (get_time) has no result", problems)


class TestRule3BatchWhole(unittest.TestCase):
    def test_passes(self):
        self.assertEqual(rule_3_batch_whole(GOOD), [])

    def test_a_duplicate_result_in_the_batch_does_not_hide_a_separated_one(self):
        history = [user(), calls("a", "b"), result("a"), result("a"), user("thanks"), result("b")]
        self.assertEqual(rule_3_batch_whole(history),
                         ["the result of call b (get_time) is separated from its batch"])

    def test_a_message_between_the_results_of_one_batch(self):
        history = [user(), calls("a", "b"), result("a"), user("thanks"), result("b")]
        self.assertEqual(rule_3_batch_whole(history),
                         ["the result of call b (get_time) is separated from its batch"])


class TestRule7RoleOrder(unittest.TestCase):
    def test_passes(self):
        self.assertEqual(rule_7_role_order([{"role": "system", "content": "rules"}] + GOOD), [])

    def test_starting_with_a_tool_result(self):
        problems = rule_7_role_order([result("a"), user()])
        self.assertIn("message 1: a tool result that doesn't follow a tool call", problems)

    def test_starting_with_the_assistant(self):
        self.assertIn("the conversation must start with a user message, not 'assistant'",
                      rule_7_role_order([answer(), user()]))

    def test_an_empty_assistant_message(self):        # e.g. a blocked reply that slipped through
        self.assertEqual(rule_7_role_order([user(), {"role": "assistant"}]),
                         ["message 2: an assistant message with no text and no tool calls"])

    def test_an_unknown_role(self):
        self.assertEqual(rule_7_role_order([user(), {"role": "robot", "content": "x"}]),
                         ["message 2 has an unknown role 'robot'"])


class TestRule7MessageShape(unittest.TestCase):
    def test_a_malformed_tool_call_is_a_violation_not_an_exception(self):
        ok = {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        for bad_call, problem in [({}, "tool call 1 has no id"),
                                  ("not an object", "tool call 1 isn't an object"),
                                  ({**ok, "type": None}, "tool call a has type None, not 'function'"),
                                  ({**ok, "function": "get_time"}, "tool call a has no function object"),
                                  ({**ok, "function": {"arguments": "{}"}}, "tool call a has no function name"),
                                  ({**ok, "function": {"name": "f"}}, "tool call a has no arguments text"),
                                  ({**ok, "function": {"name": "f", "arguments": {"x": 1}}},
                                   "tool call a has no arguments text")]:
            with self.subTest(call=bad_call):
                history = [user(), {"role": "assistant", "tool_calls": [bad_call]}]
                found = validate(history)                       # must not raise
                self.assertIn(f"message 2: {problem}", [v.problem for v in found])

    def test_a_well_formed_tool_call_has_no_problems(self):
        self.assertEqual(validate([user(), calls("a"), result("a")]), [])

    def test_a_malformed_call_with_a_matching_result_is_still_caught(self):   # rule 1 alone would pass it
        bad = {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "f"}}]}
        problems = [v.problem for v in validate([user(), bad, result("a")])]
        self.assertIn("message 2: tool call a has type None, not 'function'", problems)
        self.assertIn("message 2: tool call a has no arguments text", problems)

    def test_messages_missing_what_their_role_needs(self):
        cases = [([{"role": "user"}], "message 1: a user message with no content"),
                 ([user(), calls("a"), {"role": "tool", "content": "x"}], "message 3: a tool result with no tool_call_id"),
                 ([user(), calls("a"), {"role": "tool", "tool_call_id": "a"}], "message 3: a tool result whose content isn't text")]
        for history, problem in cases:
            with self.subTest(problem=problem):
                self.assertIn(problem, [v.problem for v in validate(history)])

    def test_ids_that_are_not_text_are_violations_not_crashes(self):
        for bad_id in ([], {}, 7, ""):
            with self.subTest(bad_id=bad_id):
                call = {"id": bad_id, "type": "function", "function": {"name": "f", "arguments": "{}"}}
                history = [user(), {"role": "assistant", "tool_calls": [call]},
                           {"role": "tool", "tool_call_id": bad_id, "content": "x"}]
                found = validate(history)                       # must not raise
                self.assertTrue(found)
                self.assertEqual({v.rule for v in found}, {"rule_7_role_order"})

    def test_a_message_that_is_not_an_object(self):
        found = validate([user(), "hello"])
        self.assertEqual([str(v) for v in found], ["rule_7_role_order: message 2 isn't an object"])


class TestRule8SeqContiguous(unittest.TestCase):
    def entries(self, *seqs):
        return [make_entry("c-1", s, "user_input", user()) for s in seqs]

    def test_passes(self):
        self.assertEqual(rule_8_seq_contiguous(self.entries(1, 2, 3)), [])

    def test_a_gap(self):                             # an entry lost
        self.assertEqual(rule_8_seq_contiguous(self.entries(1, 2, 4)),
                         ["entry 3 has seq 4 (a gap or a repeat in the ledger)"])

    def test_a_repeat(self):                          # two writers raced
        self.assertEqual(rule_8_seq_contiguous(self.entries(1, 2, 2, 3)),
                         ["entry 3 has seq 2 (a gap or a repeat in the ledger)"])


class TestValidatorNeverRaises(unittest.TestCase):
    """The guarantee itself, not one case at a time: thousands of malformed histories, and
    validate() must answer every one with violations or none, never an exception."""

    def test_fuzzed_histories(self):
        import random
        rng = random.Random(20261210)                        # fixed seed: the same cases every run
        junk = [None, 0, 7, 1.5, True, "", "x", "call_a", [], [1], {}, {"x": 1}, "assistant", "tool"]

        def value(depth=0):
            pick = rng.random()
            if depth < 2 and pick < 0.2:
                return [value(depth + 1) for _ in range(rng.randint(0, 3))]
            if depth < 2 and pick < 0.4:
                keys = ["id", "type", "function", "name", "arguments", "role", "content", "tool_call_id", "tool_calls"]
                return {rng.choice(keys): value(depth + 1) for _ in range(rng.randint(0, 4))}
            return rng.choice(junk)

        def message():
            m = {"role": rng.choice(["user", "assistant", "tool", "system", "robot", None, 3])}
            for key in ("content", "tool_calls", "tool_call_id"):
                if rng.random() < 0.6:
                    m[key] = value()
            if rng.random() < 0.3 and m["role"] == "assistant":
                m["tool_calls"] = [{"id": value(), "type": value(), "function": value()} for _ in range(rng.randint(0, 3))]
            return m if rng.random() > 0.05 else value()

        for case in range(3000):
            history = [message() for _ in range(rng.randint(0, 6))]
            try:
                found = validate(history)
            except Exception as e:                              # pragma: no cover - the failure report
                self.fail(f"case {case}: validate raised {type(e).__name__}: {e}\n{history!r}")
            self.assertIsInstance(found, list)


class TestValidate(unittest.TestCase):
    def test_a_good_history_has_no_violations(self):
        self.assertEqual(validate(GOOD), [])

    def test_violations_name_their_rule(self):
        found = validate([user(), calls("a", "b"), result("a"), user("and Delhi?")])
        self.assertEqual([v.rule for v in found], ["rule_1_calls_match_results"])
        self.assertEqual(str(found[0]), "rule_1_calls_match_results: call b (get_time) has no result")


if __name__ == "__main__":
    unittest.main()
