"""BRACS 布局适配：命名解析、类映射、跨划分泄漏与冻结清单；仅 CPU，不加载真实数据集。"""
from argparse import Namespace
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import numpy as np
from torchvision import transforms

import train

ROOT = Path(__file__).resolve().parents[1]

# 每个 split 恰好 4 个类别目录；train 内 WSI 1 同时含 N 与 PB（合法跨类）。
BASE_SPEC = {
    "train": {"0_N": [(1, "N", 1), (1, "N", 2), (2, "N", 1)],
              "1_PB": [(1, "PB", 1), (3, "PB", 1)],
              "5_DCIS": [(4, "DCIS", 1)],
              "6_IC": [(5, "IC", 1)]},
    "val": {"0_N": [(6, "N", 1)], "1_PB": [(7, "PB", 1)],
            "5_DCIS": [(8, "DCIS", 1)], "6_IC": [(9, "IC", 1)]},
    "test": {"0_N": [(10, "N", 1)], "1_PB": [(11, "PB", 1)],
             "5_DCIS": [(12, "DCIS", 1)], "6_IC": [(13, "IC", 1)]},
}


def build_tree(root, spec):
    for split, folders in spec.items():
        for folder, ids in folders.items():
            d = root / split / folder
            d.mkdir(parents=True, exist_ok=True)
            for wsi, subtype, roi in ids:
                color = (wsi * 7 % 256, subtype.__len__() * 30 % 256, roi * 50 % 256)
                Image.new("RGB", (10, 8), color).save(d / f"BRACS_{wsi}_{subtype}_{roi}.png")


def make_args(data_dir, ckpt_dir, **overrides):
    args = Namespace(num_classes=4, data_dir=str(data_dir), data_layout="bracs",
                     resize_mode="stretch", input_size=8, batch_size=4, workers=0,
                     ckpt_dir=str(ckpt_dir), split_reference="", seed=0)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def run_layout(args):
    tf = transforms.ToTensor()
    with contextlib.redirect_stdout(io.StringIO()):
        return train.get_bracs_dataloaders(args, tf, tf)


class BracsSourceIdTests(unittest.TestCase):
    def test_parses_wsi_number(self):
        self.assertEqual(
            train.extract_source_id(r"any\path\BRACS_1003658_PB_1.png", "bracs"),
            "1003658")

    def test_rejects_malformed_name(self):
        for bad in ("BRACS_1_X_1.png", "BRACS_abc_N_1.png", "slide_1_2.png"):
            with self.assertRaises(ValueError):
                train.extract_source_id(bad, "bracs")


class BracsLayoutTests(unittest.TestCase):
    def test_labels_mapping_counts_and_manifest(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            tmp = Path(tmp)
            data = tmp / "bracs"
            build_tree(data, BASE_SPEC)
            args = make_args(data, tmp / "ckpt")
            train_loader, val_loader, test_loader = run_layout(args)

            # 显式映射：0_N→3(正常) 1_PB→0(良性) 5_DCIS→1(原位癌) 6_IC→2(浸润癌)
            self.assertEqual(train_loader.dataset.targets,
                             [3, 3, 3, 0, 0, 1, 2])
            self.assertEqual(len(val_loader), 1)
            self.assertEqual(len(test_loader.dataset), 4)
            image, label = train_loader.dataset[0]
            self.assertEqual(tuple(image.shape), (3, 8, 10))

            manifest = json.loads((tmp / "ckpt" / "split.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["layout"], "bracs")
            self.assertEqual(manifest["class_to_idx"], train.BRACS_CLASS_TO_BACH)
            self.assertEqual(manifest["grouping"], "wsi_id; patient mapping unavailable")
            self.assertEqual({r["file"] for r in manifest["train"]},
                             {"train/0_N/BRACS_1_N_1.png", "train/0_N/BRACS_1_N_2.png",
                              "train/0_N/BRACS_2_N_1.png", "train/1_PB/BRACS_1_PB_1.png",
                              "train/1_PB/BRACS_3_PB_1.png", "train/5_DCIS/BRACS_4_DCIS_1.png",
                              "train/6_IC/BRACS_5_IC_1.png"})
            np.testing.assert_array_equal(args.val_pids, ["6", "7", "8", "9"])
            np.testing.assert_array_equal(args.test_pids, ["10", "11", "12", "13"])
            self.assertEqual(args.class_names, {0: "良性", 1: "原位癌", 2: "浸润癌", 3: "正常"})
            # 复用 bach_split 字段供续训校验
            self.assertEqual(args.bach_split, manifest)

    def test_cross_split_wsi_is_leakage(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            tmp = Path(tmp)
            data = tmp / "bracs"
            spec = {split: {k: list(v) for k, v in folders.items()}
                    for split, folders in BASE_SPEC.items()}
            spec["val"]["6_IC"].append((5, "IC", 2))  # WSI 5 已在 train
            build_tree(data, spec)
            with self.assertRaisesRegex(ValueError, "跨划分"):
                run_layout(make_args(data, tmp / "ckpt"))

    def test_subtype_folder_mismatch_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            tmp = Path(tmp)
            data = tmp / "bracs"
            build_tree(data, BASE_SPEC)
            Image.new("RGB", (8, 8)).save(
                data / "train" / "1_PB" / "BRACS_99_N_1.png")
            with self.assertRaisesRegex(ValueError, "亚型与类别目录不一致"):
                run_layout(make_args(data, tmp / "ckpt2"))

    def test_unexpected_class_folder_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            tmp = Path(tmp)
            data = tmp / "bracs"
            build_tree(data, BASE_SPEC)
            (data / "train" / "2_X").mkdir()
            with self.assertRaisesRegex(ValueError, "类别目录应恰为"):
                run_layout(make_args(data, tmp / "ckpt"))

    def test_existing_split_json_must_match(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            tmp = Path(tmp)
            data = tmp / "bracs"
            build_tree(data, BASE_SPEC)
            ckpt = tmp / "ckpt"
            run_layout(make_args(data, ckpt))
            # 数据变化后复用同一实验目录必须被拒绝
            build_tree(data, {"train": {"6_IC": [(50, "IC", 1)]}})
            with self.assertRaisesRegex(ValueError, "split.json 不一致"):
                run_layout(make_args(data, ckpt))

    def test_split_reference_freeze(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            tmp = Path(tmp)
            data = tmp / "bracs"
            build_tree(data, BASE_SPEC)
            ckpt = tmp / "ckpt"
            run_layout(make_args(data, ckpt))
            frozen = ckpt / "split.json"
            run_layout(make_args(data, tmp / "ckpt2", split_reference=str(frozen)))
            tampered = json.loads(frozen.read_text(encoding="utf-8"))
            tampered["train"][0]["label"] = 2
            bad = tmp / "tampered.json"
            bad.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "split-reference"):
                run_layout(make_args(data, tmp / "ckpt3", split_reference=str(bad)))


if __name__ == "__main__":
    unittest.main()
