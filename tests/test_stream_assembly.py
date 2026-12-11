"""The assembler: a Reply rebuilt from streamed fragments, however the stream happens to split it."""

import json
import unittest

from saarthi.core.reply import ReplyAssembler, ToolCall, reply_from_response
from tests.fake_client import call_piece, chunk, chunks_for, reply, tool_call


def assemble(chunks):
    a = ReplyAssembler()
    printed = [a.feed(c) for c in chunks]
    return a.reply(), printed, a


class TestText(unittest.TestCase):
    def test_text_arrives_in_pieces_and_each_piece_is_returned_for_printing(self):
        r, printed, _ = assemble([chunk(role="assistant"), chunk(content="It's "), chunk(content="18:00"),
                                  chunk(content=" in Tokyo."), chunk(finish_reason="stop")])
        self.assertEqual(r.text, "It's 18:00 in Tokyo.")
        self.assertEqual(printed, [None, "It's ", "18:00", " in Tokyo.", None])
        self.assertEqual(r.finish_reason, "stop")

    def test_empty_pieces_add_nothing(self):
        r, printed, _ = assemble([chunk(content=""), chunk(content="hi"), chunk(content=""), chunk(finish_reason="stop")])
        self.assertEqual((r.text, printed), ("hi", [None, "hi", None, None]))

    def test_no_text_at_all_is_none_not_empty(self):
        r, _, _ = assemble([chunk(role="assistant"), chunk(finish_reason="stop")])
        self.assertIsNone(r.text)


class TestToolCalls(unittest.TestCase):
    def test_arguments_split_in_awkward_places_are_joined_exactly(self):
        original = '{"city_timezone": "Asia/Tokyo", "note": "caf\\u00e9 \\"quoted\\""}'
        cuts = ['{"city_timezone": "Asia/Tok', 'yo", "note": "caf\\u00', 'e9 \\"quo', 'ted\\""}']   # mid-string, mid-escape
        self.assertEqual("".join(cuts), original)
        stream = [chunk(tool_calls=[call_piece(0, id="c1", name="get_time", arguments=cuts[0])])]
        stream += [chunk(tool_calls=[call_piece(0, arguments=c)]) for c in cuts[1:]]
        stream.append(chunk(finish_reason="tool_calls"))
        r, _, _ = assemble(stream)
        self.assertEqual(r.tool_calls, (ToolCall("c1", "get_time", original),))
        self.assertEqual(json.loads(r.tool_calls[0].arguments)["note"], 'café "quoted"')

    def test_two_parallel_calls_with_interleaved_pieces_stay_apart(self):
        stream = [chunk(tool_calls=[call_piece(0, id="a", name="get_time", arguments='{"city_')]),
                  chunk(tool_calls=[call_piece(1, id="b", name="get_time", arguments='{"city_')]),
                  chunk(tool_calls=[call_piece(0, arguments='timezone": "UTC"}')]),
                  chunk(tool_calls=[call_piece(1, arguments='timezone": "Asia/Kolkata"}')]),
                  chunk(finish_reason="tool_calls")]
        r, _, _ = assemble(stream)
        self.assertEqual([(c.id, c.arguments) for c in r.tool_calls],
                         [("a", '{"city_timezone": "UTC"}'), ("b", '{"city_timezone": "Asia/Kolkata"}')])

    def test_calls_come_back_in_index_order_even_if_they_start_out_of_order(self):
        stream = [chunk(tool_calls=[call_piece(1, id="b", name="f", arguments="{}")]),
                  chunk(tool_calls=[call_piece(0, id="a", name="f", arguments="{}")]),
                  chunk(finish_reason="tool_calls")]
        self.assertEqual([c.id for c in assemble(stream)[0].tool_calls], ["a", "b"])

    def test_a_name_repeated_on_every_piece_is_kept_once(self):   # some servers resend it each time
        stream = [chunk(tool_calls=[call_piece(0, id="a", name="get_time", arguments='{"x":')]),
                  chunk(tool_calls=[call_piece(0, name="get_time", arguments=' 1}')]),
                  chunk(finish_reason="tool_calls")]
        self.assertEqual(assemble(stream)[0].tool_calls, (ToolCall("a", "get_time", '{"x": 1}'),))

    def test_text_then_tool_calls_in_one_stream(self):
        stream = [chunk(content="Let me check. "), chunk(tool_calls=[call_piece(0, id="a", name="get_time", arguments="{}")]),
                  chunk(finish_reason="tool_calls")]
        r, _, _ = assemble(stream)
        self.assertEqual((r.text, len(r.tool_calls), r.finish_reason), ("Let me check. ", 1, "tool_calls"))


class TestTheRest(unittest.TestCase):
    def test_usage_id_model_and_chunk_count(self):
        r, _, a = assemble([chunk(content="hi", id="chatcmpl-9", model="qwen"), chunk(finish_reason="stop"),
                            chunk(usage=(120, 7))])
        self.assertEqual((r.input_tokens, r.output_tokens, r.response_id, r.model), (120, 7, "chatcmpl-9", "qwen"))
        self.assertEqual(a.chunks, 3)


class TestStreamedEqualsNonStreamed(unittest.TestCase):
    """The property: any reply, chopped into chunks of any size, reassembles into the same Reply."""

    def test_any_reply_any_chunk_size(self):
        replies = [
            reply("It's 18:00 in Tokyo."),
            reply(tool_calls=[tool_call("get_time", '{"city_timezone": "Asia/Tokyo"}', id="c1")], finish_reason="tool_calls"),
            reply("Checking both. ", tool_calls=[tool_call("get_time", '{"city_timezone": "UTC"}', id="a"),
                                                 tool_call("convert_time", '{"time": "09:00", "from_timezone": "Europe/London", '
                                                                           '"to_timezone": "Asia/Kolkata"}', id="b")],
                  finish_reason="tool_calls"),
            reply("नमस्ते, it's 23:24 IST (11:24 PM) — café", input_tokens=300, output_tokens=12),
            reply("Day one: arrive at", finish_reason="length"),
        ]
        for original in replies:
            expected = reply_from_response(original)
            for size in range(1, 9):
                with self.subTest(text=expected.text, size=size):
                    self.assertEqual(assemble(chunks_for(original, size))[0], expected)


if __name__ == "__main__":
    unittest.main()
