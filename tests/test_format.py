import unittest

from data_maker.format import trace_expression, encode, decode


class TestSpecExamples(unittest.TestCase):
    """Hand-checked samples from pipeline Part 2 (exact strings)."""

    def test_add(self):
        self.assertEqual(trace_expression("58+67"),
                         "85+76=T+85|76|0|;+5|6|1|5;+||1|52;+||0|521;A521")

    def test_sub(self):
        self.assertEqual(trace_expression("403-158"),
                         "304-851=T-304|851|0|;-04|51|1|5;-4|1|1|54;-||0|542;A542")

    def test_mul_by_one_digit(self):
        self.assertEqual(trace_expression("347*8"),
                         "743*8=T*743|8|0|;*43|8|5|6;*3|8|3|67;*|8|2|677;*|8|0|6772;A6772")

    def test_long_mul(self):
        self.assertEqual(
            trace_expression("347*28"),
            "743*82=T[743|82||0];*743|8|0|;*43|8|5|6;*3|8|3|67;*|8|2|677;*|8|0|6772;"
            "+0|6772|0|;+|772|0|6;+|72|0|67;+|2|0|677;+||0|6772;[743|2|0|6772];"
            "*743|2|0|;*43|2|1|4;*3|2|0|49;*|2|0|496;+6772|0496|0|;+772|496|0|6;"
            "+72|96|1|61;+2|6|1|617;+||0|6179;[743||00|6179];A6179")

    def test_div_state_lines(self):
        t = trace_expression("157/12")
        for state in ("[751|21||];", "[75|21|1|0];", "[7|21|3|10];", "[|21|1|310];"):
            self.assertIn(state, t)
        self.assertTrue(t.endswith("A31r1"))

    def test_mixed_braces(self):
        t = trace_expression("(12+7)*3-4")
        self.assertIn("{91*3-4}", t)
        self.assertIn("{75-4}", t)
        self.assertTrue(t.endswith("A35"))

    def test_negative_sub_swaps(self):
        t = trace_expression("3-5")  # = -2, reversed answer shares sign up front
        self.assertTrue(t.endswith("A-2"), t)

    def test_zero_cases(self):
        self.assertTrue(trace_expression("0+0").endswith("A0"))
        self.assertTrue(trace_expression("0*5").endswith("A0"))
        self.assertTrue(trace_expression("5/9").endswith("A0r5"))
        self.assertTrue(trace_expression("100/10").endswith("A01r0"))  # 10 reversed = 01

    def test_token_roundtrip(self):
        for q in ("58+67", "347*28", "157/12", "(12+7)*3-4"):
            t = trace_expression(q)
            self.assertEqual(decode(encode(t)), t)
            self.assertEqual(len(set(encode(t))) <= 40, True)


if __name__ == "__main__":
    unittest.main()
