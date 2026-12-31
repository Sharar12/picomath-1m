import json
import os
import shutil
import unittest

from model.model import require_cuda


class TestLabelAlignment(unittest.TestCase):
    def test_labels_align_with_next_token_after_eq(self):
        # Regression: labels[q] must equal input[q] for q after '=' so that
        # logits[:, :-1] vs labels[:, 1:] trains true next-token prediction.
        import torch
        from train.train_loop import _batch_tensors
        from data_maker.format import trace_expression
        texts = [trace_expression("58+67"), trace_expression("403-158")]
        x, labels = _batch_tensors(texts, torch.device("cpu"))
        for i, t in enumerate(texts):
            eq = t.index("=")
            start = eq + 1 + 1  # first supervised token in encoded seq (START offset)
            for q in range(start, x.shape[1]):
                if q < 1 + len(t):
                    self.assertEqual(int(labels[i, q]), int(x[i, q]),
                                     f"row {i} pos {q}")
            # nothing supervised before start
            self.assertTrue(torch.all(labels[i, :start] == -100))


class TestTrainSmoke(unittest.TestCase):
    def test_short_run_checkpoint_roundtrip(self):
        require_cuda()
        with open("configs/model_a.json") as f:
            model_cfg = json.load(f)
        with open("configs/train.json") as f:
            train_cfg = json.load(f)
        with open("configs/stages.json") as f:
            stage = json.load(f)["stage1"]
        train_cfg.update(warmup_steps=2, tokens_per_step=2048, min_batch_samples=8,
                         max_batch_samples=16, checkpoint_every=100000, log_every=1)
        run_dir = os.path.join("runs", "_smoke_test")
        if os.path.exists(run_dir):
            shutil.rmtree(run_dir)
        try:
            from train.train_loop import train, load_checkpoint
            out = train(model_cfg, train_cfg, stage, steps=3, run_dir=run_dir, val_fn=None)
            self.assertEqual(out["steps"], 3)
            self.assertGreater(out["tokens"], 0)
            model, ck = load_checkpoint(os.path.join(run_dir, "last.pt"))
            self.assertEqual(model.param_count, 994_688)
            self.assertEqual(ck["step"], 3)
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
