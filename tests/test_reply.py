"""Reply: our own shape for one model reply, and its translation from a non-streamed response."""

import unittest

from saarthi.core.reply import Reply, ToolCall, reply_from_response
from tests.fake_client import reply, tool_call


class TestReplyFromResponse(unittest.TestCase):
    def test_every_field_is_carried_over(self):
        r = reply_from_response(reply(tool_calls=[tool_call("get_time", '{"city_timezone": "UTC"}', id="c1")],
                                      finish_reason="tool_calls", input_tokens=12, output_tokens=3))
        self.assertEqual(r.tool_calls, (ToolCall("c1", "get_time", '{"city_timezone": "UTC"}'),))
        self.assertEqual((r.text, r.finish_reason, r.input_tokens, r.output_tokens), (None, "tool_calls", 12, 3))

    def test_a_plain_answer(self):
        r = reply_from_response(reply("Hello."))
        self.assertEqual((r.text, r.tool_calls, r.finish_reason), ("Hello.", (), "stop"))


class TestReplyAsAMessage(unittest.TestCase):
    def test_text_only(self):
        self.assertEqual(Reply("Hello.", (), "stop").message(), {"role": "assistant", "content": "Hello."})

    def test_tool_calls_only_and_no_content_key(self):
        message = Reply(None, (ToolCall("c1", "get_time", "{}"),), "tool_calls").message()
        self.assertEqual(message, {"role": "assistant", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}]})


if __name__ == "__main__":
    unittest.main()
