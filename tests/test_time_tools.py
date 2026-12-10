"""The app's time tools: get_time and convert_time give both 24-hour and 12-hour forms."""

import unittest

from saarthi.__main__ import TOOL_SPECS, TOOLS, convert_time, get_time


class TestTimeTools(unittest.TestCase):
    def test_get_time_gives_both_forms(self):
        self.assertRegex(get_time("Asia/Kolkata"), r"^\w{3} \d{4}-\d\d-\d\d \d\d:\d\d IST \(\d{1,2}:\d\d [AP]M\)$")

    def test_convert_a_full_date_and_time(self):
        self.assertEqual(convert_time("2026-12-09 23:24", "Asia/Kolkata", "Asia/Tokyo"),
                         "Wed 2026-12-09 23:24 IST (11:24 PM) = Thu 2026-12-10 02:54 JST (2:54 AM)")

    def test_convert_a_time_today(self):
        result = convert_time("09:00", "Europe/London", "Asia/Kolkata")
        self.assertRegex(result, r"09:00 (GMT|BST) \(9:00 AM\) = .* \d\d:\d\d IST")

    def test_a_time_in_the_spring_gap_does_not_exist(self):          # clocks jump 01:00 → 02:00
        with self.assertRaisesRegex(ValueError, "doesn't exist in Europe/London"):
            convert_time("2026-03-29 01:30", "Europe/London", "Asia/Kolkata")

    def test_a_time_in_the_autumn_overlap_gives_both_conversions(self):   # clocks go back 02:00 → 01:00
        result = convert_time("2026-10-25 01:30", "Europe/London", "Asia/Kolkata")
        self.assertIn("happens twice", result)
        self.assertIn("01:30 BST (1:30 AM) = Sun 2026-10-25 06:00 IST", result)
        self.assertIn("01:30 GMT (1:30 AM) = Sun 2026-10-25 07:00 IST", result)

    def test_every_tool_has_a_spec_with_the_same_name(self):
        self.assertEqual({t["function"]["name"] for t in TOOL_SPECS}, set(TOOLS))


class TestContextLimitSetting(unittest.TestCase):
    def test_option_beats_environment_beats_default(self):
        from saarthi.__main__ import DEFAULT_MAX_CONTEXT_TOKENS, max_context_tokens
        self.assertEqual(max_context_tokens(8000, {"MAX_CONTEXT_TOKENS": "24000"}), 8000)
        self.assertEqual(max_context_tokens(None, {"MAX_CONTEXT_TOKENS": "24000"}), 24000)
        self.assertEqual(max_context_tokens(None, {}), DEFAULT_MAX_CONTEXT_TOKENS)

    def test_a_nonsense_limit_is_refused(self):
        from saarthi.__main__ import max_context_tokens
        for env in ({"MAX_CONTEXT_TOKENS": "0"}, {"MAX_CONTEXT_TOKENS": "32k"}):
            with self.subTest(env=env), self.assertRaises(SystemExit) as e:
                max_context_tokens(None, env)
            self.assertIn("context limit", str(e.exception))
        with self.assertRaises(SystemExit):
            max_context_tokens(0, {})


if __name__ == "__main__":
    unittest.main()
