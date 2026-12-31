"""Synthetic checks for the 041 G/L preparation: never load BACH images or run a real experiment."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from feature_probe import atomic_torch_save, cache_contract, canonical_sha
from local_correction_probe import (CorrectionHead, check_whole_cache, fit,
                                    load_inputs, whole_cache_contract)


def build_synthetic_caches(root, manifest, seed_contract_sha="a"):
    whole_contract = whole_cache_contract(manifest, seed_contract_sha)
    local_contract = cache_contract(manifest, seed_contract_sha)
    whole_dir, local_dir = root / "whole", root / "cacheA"
    whole_dir.mkdir(parents=True)
    local_dir.mkdir(parents=True)
    (whole_dir / "contract.json").write_text(json.dumps(whole_contract), encoding="utf-8")
    (local_dir / "contract.json").write_text(json.dumps(local_contract), encoding="utf-8")
    generator = torch.Generator().manual_seed(7)
    for split in ("train", "val"):
        (whole_dir / split).mkdir(parents=True)
        (local_dir / split).mkdir(parents=True)
        for row in manifest[split]:
            stem = Path(row["file"]).stem
            vector = torch.randn(512, generator=generator)
            logits = torch.randn(4, generator=generator)
            patches = torch.randn(12, 512, generator=generator)
            atomic_torch_save({"row": row, "split": split,
                               "contract_sha256": canonical_sha(whole_contract),
                               "vector": vector, "logits": logits}, whole_dir / split / (stem + ".pt"))
            atomic_torch_save({"row": row, "split": split,
                               "contract_sha256": canonical_sha(local_contract),
                               "features": patches}, local_dir / split / (stem + ".pt"))
    return whole_dir, local_dir, whole_contract, local_contract


def synthetic_manifest():
    manifest = {"schema": "feature-probe-036-v1", "reference_best_sha256": ["a", "b", "c"],
                "train": [], "val": []}
    for split, count in (("train", 16), ("val", 8)):
        for i in range(count):
            label = i % 4
            manifest[split].append({"file": f"Benign/{split}{i}.tif", "label": label,
                                    "image_sha256": str(i), "patient_id": None})
    return manifest


class LocalCorrectionTests(unittest.TestCase):
    def test_zero_correction_equals_reference_at_init(self):
        head = CorrectionHead().eval()
        patches = torch.randn(3, 12, 512)
        logits = torch.randn(3, 4)
        with torch.no_grad():
            correction = head(patches)[1]
        self.assertTrue(torch.equal(correction, torch.zeros(3, 4)))
        self.assertTrue(torch.equal((logits + correction).softmax(1), logits.softmax(1)))

    def test_g_l_parameter_count_identical(self):
        shapes_g = {k: tuple(v.shape) for k, v in CorrectionHead().state_dict().items()}
        shapes_l = {k: tuple(v.shape) for k, v in CorrectionHead().state_dict().items()}
        self.assertEqual(shapes_g, shapes_l)
        total = sum(v.numel() for v in CorrectionHead().parameters())
        self.assertEqual(total, 512 * 64 + 64 + 64 + 1 + 512 * 4 + 4)

    def test_gradients_only_enter_new_module(self):
        head = CorrectionHead()
        patches = torch.randn(4, 12, 512)
        logits = torch.randn(4, 4)
        self.assertFalse(logits.requires_grad)
        loss = torch.nn.functional.cross_entropy(logits + head(patches)[1],
                                                 torch.tensor([0, 1, 2, 3]))
        loss.backward()
        for name, parameter in head.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            if name.startswith("corrector"):
                self.assertTrue(torch.any(parameter.grad != 0))
        head.corrector.weight.data.normal_()
        head.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(logits + head(patches)[1],
                                                 torch.tensor([0, 1, 2, 3]))
        loss.backward()
        self.assertTrue(torch.any(head.attention_v.weight.grad != 0))
        self.assertTrue(torch.any(head.attention_u.weight.grad != 0))

    def test_patch_permutation_does_not_change_output(self):
        head = CorrectionHead()
        head.corrector.weight.data.normal_()
        head.corrector.bias.data.normal_()
        patches = torch.randn(2, 12, 512)
        permutation = patches[:, torch.randperm(12)]
        with torch.no_grad():
            own, correction = head(patches)
            shuffled, shuffled_correction = head(permutation)
        self.assertTrue(torch.allclose(own, shuffled, rtol=1e-5, atol=1e-6))
        self.assertTrue(torch.allclose(correction, shuffled_correction, rtol=1e-5, atol=1e-6))

    def test_whole_cache_rejects_identity_swaps_and_damage(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            manifest = synthetic_manifest()
            whole_dir, _, whole_contract, _ = build_synthetic_caches(root, manifest)
            row = manifest["train"][0]
            path = whole_dir / "train" / (Path(row["file"]).stem + ".pt")
            self.assertIsNotNone(check_whole_cache(path, row, "train", whole_contract))
            self.assertIsNone(check_whole_cache(path, {**row, "label": 2}, "train", whole_contract))
            self.assertIsNone(check_whole_cache(path, {**row, "image_sha256": "zz"}, "train", whole_contract))
            self.assertIsNone(check_whole_cache(path, row, "val", whole_contract))
            other = manifest["train"][1]
            self.assertIsNone(check_whole_cache(path, other, "train", whole_contract))
            path.write_bytes(b"damaged")
            self.assertIsNone(check_whole_cache(path, row, "train", whole_contract))

    def test_same_count_image_swap_is_rejected_by_load_inputs(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            manifest = synthetic_manifest()
            whole_dir, local_dir, whole_contract, local_contract = build_synthetic_caches(root, manifest)
            first, second = manifest["train"][0], manifest["train"][1]
            first_path = whole_dir / "train" / (Path(first["file"]).stem + ".pt")
            second_path = whole_dir / "train" / (Path(second["file"]).stem + ".pt")
            first_path, second_path = first_path.read_bytes(), second_path.read_bytes()
            (whole_dir / "train" / (Path(first["file"]).stem + ".pt")).write_bytes(second_path)
            with self.assertRaisesRegex(ValueError, "whole cache"):
                load_inputs(manifest, whole_dir, local_dir, whole_contract, local_contract, "L")

    def test_one_label_and_vector_per_image(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            manifest = synthetic_manifest()
            whole_dir, local_dir, whole_contract, local_contract = build_synthetic_caches(root, manifest)
            for group in ("G", "L"):
                data = load_inputs(manifest, whole_dir, local_dir, whole_contract, local_contract, group)
                for split, count in (("train", 16), ("val", 8)):
                    patches, logits, labels = data[split]
                    self.assertEqual(tuple(patches.shape), (count, 12, 512))
                    self.assertEqual(tuple(logits.shape), (count, 4))
                    self.assertEqual(tuple(labels.shape), (count,))
            (whole_dir / "train" / "train0.pt").unlink()
            with self.assertRaisesRegex(ValueError, "whole cache"):
                load_inputs(manifest, whole_dir, local_dir, whole_contract, local_contract, "G")

    def test_normalization_fits_train_only(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            manifest = synthetic_manifest()
            whole_dir, local_dir, whole_contract, local_contract = build_synthetic_caches(root, manifest)
            data = load_inputs(manifest, whole_dir, local_dir, whole_contract, local_contract, "L")
            train_flat = data["train"][0].reshape(-1, 512)
            all_flat = torch.cat([train_flat, data["val"][0].reshape(-1, 512)])
            mean, std = train_flat.mean(0), train_flat.std(0, unbiased=False).clamp_min(1e-6)
            self.assertFalse(torch.allclose(mean, all_flat.mean(0)))
            fit(manifest, whole_dir, local_dir, 0, "L", root / "probe", epochs=1)
            saved = torch.load(root / "probe" / "last.pt", map_location="cpu", weights_only=False)
            self.assertTrue(torch.equal(saved["mean"], mean))

    def test_contract_seed_binding_is_enforced(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            manifest = synthetic_manifest()
            whole_dir, local_dir, _, _ = build_synthetic_caches(root, manifest, seed_contract_sha="a")
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                fit(manifest, whole_dir, local_dir, 1, "L", root / "bad")

    def test_resume_matches_continuous_and_logs_are_never_overwritten(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            manifest = synthetic_manifest()
            whole_dir, local_dir, _, _ = build_synthetic_caches(root, manifest)
            fit(manifest, whole_dir, local_dir, 0, "L", root / "clean", epochs=3)
            calls = {"n": 0}

            def interrupted(*args, **kwargs):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise RuntimeError("synthetic interruption")
                from local_correction_probe import compute_metrics
                return compute_metrics(*args, **kwargs)

            with patch("local_correction_probe.compute_metrics", side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                    fit(manifest, whole_dir, local_dir, 0, "L", root / "resumed", epochs=3)
            first_log = (root / "resumed" / "attempt_000.csv").read_text(encoding="utf-8")
            fit(manifest, whole_dir, local_dir, 0, "L", root / "resumed", epochs=3)
            clean = torch.load(root / "clean" / "last.pt", map_location="cpu", weights_only=False)
            resumed = torch.load(root / "resumed" / "last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(clean["epoch"], resumed["epoch"])
            for key in clean["model"]:
                self.assertTrue(torch.equal(clean["model"][key], resumed["model"][key]))
            # The resumed attempt writes a new log and never rewrites the interrupted one.
            self.assertEqual(first_log, (root / "resumed" / "attempt_000.csv").read_text(encoding="utf-8"))
            self.assertTrue((root / "resumed" / "attempt_001.csv").is_file())
            with self.assertRaisesRegex(ValueError, "recipe changed"):
                fit(manifest, whole_dir, local_dir, 0, "L", root / "clean", epochs=5)
            # G and L must not share one output directory: the recipe binds the group.
            with self.assertRaisesRegex(ValueError, "recipe changed"):
                fit(manifest, whole_dir, local_dir, 0, "G", root / "clean", epochs=3)


if __name__ == "__main__":
    unittest.main()
