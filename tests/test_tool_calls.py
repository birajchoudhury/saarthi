"""Tool calls: bad arguments, unknown tools and tool exceptions become feedback for the model."""

import unittest

from saarthi.core.loop import parse_arguments, run
from tests.fake_client import FakeClient, reply, tool_call
from tests.support import AgentRunTestCase


class TestToolCallErrors(AgentRunTestCase):
    def test_broken_json_goes_back_to_the_model_which_recovers(self):
        bad = tool_call("get_time", "{city_timezone: Asia/Tokyo}")
        client = FakeClient(reply(tool_calls=[bad], finish_reason="tool_calls"), reply("Sorry, it is noon."))
        o = self.run_with(client)
        self.assertEqual(o.kind, "completed")
        self.assertEqual(self.tool_runs, [])
        fed_back = client.requests[1]["messages"][-1]["content"]
        self.assertTrue(fed_back.startswith("Error: arguments were not valid JSON"), fed_back)
        self.assertEqual(self.op("execute_tool")[0]["attrs"]["error.type"], "invalid_arguments")

    def test_unknown_tool_and_tool_exceptions_are_fed_back(self):
        calls = [tool_call("send_email", "{}", id="a"),
                 tool_call("get_time", '{"wrong_name": 1}', id="b")]
        client = FakeClient(reply(tool_calls=calls, finish_reason="tool_calls"), reply("ok"))
        o = self.run_with(client)
        self.assertEqual(o.kind, "completed")
        a, b = client.requests[1]["messages"][-2:]
        self.assertIn("unknown tool 'send_email'", a["content"])
        self.assertIn("TypeError", b["content"])
        errors = sorted(s["attrs"]["error.type"] for s in self.op("execute_tool"))
        self.assertEqual(errors, ["TypeError", "unknown_tool"])


    def test_a_tools_own_lookup_error_is_not_reported_as_an_unknown_tool(self):
        def get_time(city_timezone):
            raise KeyError(f"No time zone found with key {city_timezone}")  # what zoneinfo raises

        client = FakeClient(reply(tool_calls=[tool_call("get_time", '{"city_timezone": "Mars/Olympus"}')],
                                  finish_reason="tool_calls"), reply("ok"))
        run("q", client=client, provider="openai", model="fake-model", tools={"get_time": get_time},
            tool_specs=[], tracer=self.tracer)
        fed_back = client.requests[1]["messages"][-1]["content"]
        self.assertTrue(fed_back.startswith("Error: KeyError"), fed_back)
        self.assertNotIn("unknown tool", fed_back)


class TestParseArguments(unittest.TestCase):
    def test_valid_object(self):
        self.assertEqual(parse_arguments('{"a": 1}'), ({"a": 1}, None))

    def test_empty_means_no_arguments(self):
        self.assertEqual(parse_arguments(""), ({}, None))

    def test_invalid_json_is_a_problem_not_an_exception(self):
        args, problem = parse_arguments('{"a": ')
        self.assertIsNone(args)
        self.assertIn("not valid JSON", problem)

    def test_non_object_is_a_problem(self):
        self.assertIn("JSON object", parse_arguments("[1, 2]")[1])


if __name__ == "__main__":
    unittest.main()
