"""interpret(): how each model reply is classified before the loop acts on it."""

import unittest

from saarthi.core.loop import interpret
from saarthi.core.reply import reply_from_response
from tests.fake_client import reply
from tests.support import UTC


class TestInterpret(unittest.TestCase):
    def test_decisions(self):
        cases = [
            (reply("x", finish_reason="stop"), "answer"),
            (reply(tool_calls=[UTC], finish_reason="tool_calls"), "tools"),
            (reply(tool_calls=[UTC], finish_reason="stop"), "tools"),        # provider quirk
            (reply(tool_calls=[UTC], finish_reason="length"), "truncated"),  # cut-off wins
            (reply(tool_calls=[UTC], finish_reason="content_filter"), "blocked"),
            (reply(None, finish_reason="tool_calls"), "unknown"),            # says tools, has none
            (reply("x", finish_reason=None), "unknown"),
        ]
        for response, expected in cases:
            with self.subTest(expected=expected, finish_reason=response.choices[0].finish_reason):
                self.assertEqual(interpret(reply_from_response(response)).kind, expected)

    def test_keeps_the_raw_finish_reason(self):
        self.assertEqual(interpret(reply_from_response(reply("x", finish_reason="something_new"))).finish_reason,
                         "something_new")


if __name__ == "__main__":
    unittest.main()
