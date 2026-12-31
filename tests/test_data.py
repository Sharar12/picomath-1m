import random
import unittest

from data_maker.checker import check_sample
from data_maker.format import trace_expression, encode, decode
from data_maker.sampler import make_sample, make_drill, split_of, fingerprint


class TestData(unittest.TestCase):
    def test_generated_samples_pass_checker(self):
        rng = random.Random(42)
        specs = [
            {"op": "add", "a_len": (1, 12), "b_len": (1, 12)},
            {"op": "sub", "a_len": (1, 12), "b_len": (1, 12)},
            {"op": "mul1", "a_len": (1, 12)},
            {"op": "mul", "a_len": (1, 6), "b_len": (2, 6)},
            {"op": "div", "a_len": (1, 8), "b_len": (1, 3)},
            {"op": "mixed", "max_ops": 4, "num_len": (1, 3)},
        ]
        for spec in specs:
            for _ in range(60):
                s = make_sample(rng, spec, split="train")
                self.assertEqual(check_sample(s.text), [], (spec, s.question))
                self.assertEqual(decode(encode(s.text)), s.text)

    def test_checker_catches_corruption(self):
        t = trace_expression("58+67")
        bad = t.replace("+5|6|1|5;", "+5|6|0|5;")
        self.assertNotEqual(check_sample(bad), [])
        bad2 = t.replace("A521", "A511")
        self.assertNotEqual(check_sample(bad2), [])

    def test_splits_disjoint(self):
        rng = random.Random(1)
        spec = {"op": "add", "a_len": (3, 6), "b_len": (3, 6)}
        train_fps = {fingerprint(make_sample(rng, spec, split="train").question)
                     for _ in range(200)}
        val_fps = {fingerprint(make_sample(rng, spec, split="val").question)
                   for _ in range(200)}
        test_fps = {fingerprint(make_sample(rng, spec, split="test").question)
                    for _ in range(200)}
        self.assertFalse(train_fps & val_fps)
        self.assertFalse(train_fps & test_fps)
        self.assertFalse(val_fps & test_fps)
        # commutativity: a+b and b+a share a fingerprint
        self.assertEqual(fingerprint("58+67"), fingerprint("67+58"))
        self.assertEqual(split_of("58+67"), split_of("67+58"))

    def test_drills_are_valid_next_lines(self):
        rng = random.Random(3)
        for _ in range(100):
            d = make_drill(rng)
            ctx, target = d.text.split("=T")
            self.assertTrue(target.endswith(";"), d.text)
            self.assertEqual(decode(encode(d.text)), d.text)

    def test_final_answers_exact(self):
        from data_maker.checker import eval_normal
        from data_maker.format import unrev_str
        rng = random.Random(9)
        for spec in ({"op": "add"}, {"op": "sub"}, {"op": "mul", "a_len": (2, 4), "b_len": (2, 4)},
                     {"op": "mixed", "max_ops": 4, "num_len": (1, 3)}):
            for _ in range(30):
                s = make_sample(rng, spec, split="train")
                ans = s.text.rsplit("A", 1)[1]
                self.assertEqual(int(unrev_str(ans)), eval_normal(s.question), s.question)


if __name__ == "__main__":
    unittest.main()
