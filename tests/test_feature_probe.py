"""Synthetic checks only: never load BACH images or run a real experiment."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from feature_probe import (aggregate_cache, atomic_torch_save, cache_contract,
                           canonical_sha, check_cache, current_features, fit,
                           train_statistics)
from feature_probe_manifest import checked_splits, CLASSES, GRID


class TinyFusion(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gap = torch.nn.AdaptiveAvgPool2d(1)
        self.fc = torch.nn.Linear(512, 4)

    def forward(self, image):
        return self.fc(self.gap(image).flatten(1))


class FeatureProbeTests(unittest.TestCase):
    def test_frozen_grid_and_group_split_checks(self):
        self.assertEqual(len(GRID), 12)
        self.assertEqual(len({(x, y) for x0, y0, x1, y1 in GRID
                              for x in range(x0, x1, 512)
                              for y in range(y0, y1, 512)}), 12)
        self.assertEqual(sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in GRID), 2048 * 1536)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            split = {"data_dir": str(root), "class_to_idx": CLASSES}
            for name, count in (("train", 60), ("val", 20), ("test", 20)):
                split[name] = [{"file": f"{cls}/{name}_{i:03d}_{label}.tif", "label": label,
                                "group_id": f"unknown:{name}_{i:03d}_{label}", "patient_id": None}
                               for cls, label in CLASSES.items() for i in range(count)]
            paths = [root / f"split{i}.json" for i in range(3)]
            for path in paths:
                path.write_text(json.dumps(split), encoding="utf-8")
            self.assertEqual(len(checked_splits(paths)["train"]), 240)
            bad = json.loads(json.dumps(split))
            bad["val"][0]["group_id"] = bad["train"][0]["group_id"]
            for path in paths:
                path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "group crosses"):
                checked_splits(paths)

    def test_gap_adapter_and_patch_aggregation(self):
        model = TinyFusion().eval().requires_grad_(False)
        image = torch.randn(12, 512, 2, 2)
        features = current_features(model, image)
        self.assertTrue(torch.allclose(model.fc(features), model(image)))
        self.assertEqual(tuple(features.mean(0).shape), (512,))

    def test_cache_rejects_changed_identity_and_damage(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "row.pt"
            row = {"file": "Benign/b001.tif", "label": 0, "image_sha256": "a"}
            contract = {"encoder": "synthetic", "class_to_idx": {"Benign": 0}}
            atomic_torch_save({"row": row, "split": "train",
                               "contract_sha256": canonical_sha(contract),
                               "features": torch.ones(12, 512)}, path)
            self.assertIsNotNone(check_cache(path, row, "train", contract))
            self.assertIsNone(check_cache(path, {**row, "image_sha256": "b"}, "train", contract))
            self.assertIsNone(check_cache(path, {**row, "label": 1}, "train", contract))
            self.assertIsNone(check_cache(path, row, "val", contract))
            self.assertIsNone(check_cache(path, row, "train", {"encoder": "other"}))
            path.write_bytes(b"damaged")
            self.assertIsNone(check_cache(path, row, "train", contract))

    def test_train_only_normalization_and_resume(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            root = Path(directory)
            manifest = {"schema": "feature-probe-036-v1", "reference_best_sha256": ["a", "b", "c"],
                        "train": [], "val": []}
            contract = cache_contract(manifest, "a")
            (root / "cache").mkdir()
            (root / "cache" / "contract.json").write_text(json.dumps(contract), encoding="utf-8")
            for split, count in (("train", 16), ("val", 8)):
                (root / "cache" / split).mkdir()
                for i in range(count):
                    label = i % 4
                    row = {"file": f"Benign/{split}{i}.tif", "label": label,
                           "image_sha256": str(i), "patient_id": None}
                    manifest[split].append(row)
                    tensor = torch.full((12, 512), float(label + i / 100))
                    atomic_torch_save({"row": row, "split": split,
                                       "contract_sha256": canonical_sha(contract),
                                       "features": tensor}, root / "cache" / split / f"{split}{i}.pt")
            # The manifest is finalized before cache contract creation.
            contract = cache_contract(manifest, "a")
            (root / "cache" / "contract.json").write_text(json.dumps(contract), encoding="utf-8")
            for split in ("train", "val"):
                for row in manifest[split]:
                    atomic_torch_save({"row": row, "split": split,
                                       "contract_sha256": canonical_sha(contract),
                                       "features": torch.full((12, 512),
                                                              float(row["label"] + int(row["image_sha256"]) / 100))},
                                      root / "cache" / split / (Path(row["file"]).stem + ".pt"))
            train_x, _ = aggregate_cache(manifest, root / "cache", contract, "train")
            val_x, _ = aggregate_cache(manifest, root / "cache", contract, "val")
            mean, std = train_statistics(train_x)
            self.assertTrue(torch.allclose(mean, train_x.mean(0)))
            self.assertFalse(torch.allclose(mean, torch.cat([train_x, val_x]).mean(0)))
            fit(manifest, root / "cache", 0, root / "clean", epochs=3)
            from feature_probe import compute_metrics
            calls = {"n": 0}

            def interrupted(*args, **kwargs):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise RuntimeError("synthetic interruption")
                return compute_metrics(*args, **kwargs)

            with patch("feature_probe.compute_metrics", side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                    fit(manifest, root / "cache", 0, root / "resumed", epochs=3)
            fit(manifest, root / "cache", 0, root / "resumed", epochs=3)
            clean = torch.load(root / "clean" / "last.pt", weights_only=False)
            resumed = torch.load(root / "resumed" / "last.pt", weights_only=False)
            self.assertEqual(clean["epoch"], resumed["epoch"])
            for key in clean["model"]:
                self.assertTrue(torch.equal(clean["model"][key], resumed["model"][key]))


if __name__ == "__main__":
    unittest.main()
