"""Synthetic 037 model checks; no BACH data or real training."""
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from mid_bypass_model import MidBypassFusion
from model import SqueezeNetSEMautoMobileViT


class MidBypassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_zero_bypass_preserves_original_output_and_rng(self):
        torch.manual_seed(7)
        base = SqueezeNetSEMautoMobileViT(num_classes=4, pretrained=False)
        after_base = torch.get_rng_state().clone()
        torch.manual_seed(7)
        candidate = MidBypassFusion()
        self.assertTrue(torch.equal(after_base, torch.get_rng_state()))
        missing = candidate.load_state_dict(base.state_dict())
        self.assertEqual(missing.missing_keys, ["mid_proj.weight"])
        self.assertEqual(missing.unexpected_keys, [])
        base.eval()
        candidate.eval()
        x = torch.randn(1, 3, 384, 384)
        with torch.no_grad():
            self.assertTrue(torch.equal(base(x), candidate(x)))
        self.assertEqual(candidate.mid_proj.weight.numel(), 32768)
        self.assertEqual(torch.count_nonzero(candidate.mid_proj.weight).item(), 0)

    def test_bypass_gradient_and_strict_transfer_whitelist(self):
        model = MidBypassFusion().train()
        x = torch.randn(2, 3, 384, 384)
        loss = F.cross_entropy(model(x), torch.tensor([0, 1]))
        loss.backward()
        gradient = model.mid_proj.weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(torch.count_nonzero(gradient).item(), 0)
        bad = dict(model.state_dict())
        bad.pop("mid_proj.weight")
        bad.pop("fc.weight")
        with self.assertRaisesRegex(RuntimeError, "key mismatch"):
            model.load_state_dict(bad)

    def test_full_model_and_optimizer_resume_state(self):
        model = MidBypassFusion()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        x = torch.randn(2, 3, 384, 384)
        F.cross_entropy(model(x), torch.tensor([0, 1])).backward()
        optimizer.step()
        scheduler.step()
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "last.pt"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "epoch": 0,
                        "rng": torch.get_rng_state()}, path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
            restored = MidBypassFusion()
            restored.load_state_dict(saved["model"], strict=True)
            opt2 = torch.optim.AdamW(restored.parameters(), lr=2e-5)
            opt2.load_state_dict(saved["optimizer"])
            sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lambda _: 1.0)
            sched2.load_state_dict(saved["scheduler"])
            self.assertTrue(torch.equal(model.mid_proj.weight, restored.mid_proj.weight))
            self.assertEqual(len(optimizer.state), len(opt2.state))
            self.assertEqual(scheduler.last_epoch, sched2.last_epoch)
            self.assertEqual(saved["epoch"], 0)


if __name__ == "__main__":
    unittest.main()
