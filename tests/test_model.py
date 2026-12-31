import json
import math
import unittest

import torch
import torch.nn.functional as F

from model.model import PicoMath, count_params, require_cuda


def _cfg(name):
    with open(f"configs/{name}.json") as f:
        return json.load(f)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = require_cuda()

    def test_param_counts_exact(self):
        a = PicoMath(_cfg("model_a")).to(self.device)
        b = PicoMath(_cfg("model_b")).to(self.device)
        self.assertEqual(count_params(a), 994_688)
        self.assertEqual(count_params(b), 937_280)
        self.assertLessEqual(count_params(a), 1_000_000)
        self.assertLessEqual(count_params(b), 1_000_000)

    def test_over_limit_stops(self):
        cfg = _cfg("model_a"); cfg["d_model"] = 512
        with self.assertRaises(SystemExit):
            PicoMath(cfg).to(self.device)

    def test_causality(self):
        m = PicoMath(_cfg("model_a")).to(self.device).eval()
        x = torch.randint(0, 28, (2, 24), device=self.device)
        x2 = x.clone(); x2[:, 20:] = torch.randint(0, 28, (2, 4), device=self.device)
        with torch.no_grad():
            y1, y2 = m(x), m(x2)
        self.assertTrue(torch.allclose(y1[:, :20], y2[:, :20], atol=1e-5))

    def test_initial_loss_near_ln40(self):
        torch.manual_seed(0)
        m = PicoMath(_cfg("model_a")).to(self.device)
        x = torch.randint(3, 28, (16, 64), device=self.device)
        with torch.no_grad():
            loss = F.cross_entropy(m(x)[:, :-1].reshape(-1, 40).float(), x[:, 1:].reshape(-1))
        self.assertAlmostEqual(float(loss), math.log(40), delta=0.6)

    def test_generate_batched_prefix(self):
        from eval.evaluate import generate_batched
        m = PicoMath(_cfg("model_a")).to(self.device).eval()
        outs = generate_batched(m, ["85+76=T", "304-851=T"], max_new=5, batch_size=2)
        self.assertTrue(outs[0].startswith("85+76=T"), outs)
        self.assertTrue(outs[1].startswith("304-851=T"), outs)
        self.assertLessEqual(len(outs[0]), len("85+76=T") + 5)

    def test_memorize_32_samples(self):
        # spec check on a small fast config (real configs checked above):
        cfg = _cfg("model_a"); cfg.update(d_model=64, n_layer=2, n_head=4, ff_dim=128)
        torch.manual_seed(0)
        m = PicoMath(cfg).to(self.device).train()
        x = torch.randint(3, 28, (32, 40), device=self.device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        for _ in range(300):
            opt.zero_grad()
            loss = F.cross_entropy(m(x)[:, :-1].reshape(-1, 40), x[:, 1:].reshape(-1))
            loss.backward(); opt.step()
        self.assertLess(float(loss), 0.05)


if __name__ == "__main__":
    unittest.main()
