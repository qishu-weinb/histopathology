"""Prepare the frozen 036 whole-image patch manifest; no model execution."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


CLASSES = {"Benign": 0, "InSitu": 1, "Invasive": 2, "Normal": 3}
GRID = [[x, y, x + 512, y + 512] for y in (0, 512, 1024)
        for x in (0, 512, 1024, 1536)]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_splits(paths):
    splits = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    base = splits[0]
    if base["class_to_idx"] != CLASSES or len(splits) != 3:
        raise ValueError("Expected three reference splits with the fixed class order")
    for other in splits[1:]:
        for name in ("train", "val", "test"):
            if other[name] != base[name]:
                raise ValueError(f"Reference {name} split differs")
        if other["data_dir"] != base["data_dir"]:
            raise ValueError("Reference data roots differ")
    groups = []
    seen_files = set()
    for name in ("train", "val", "test"):
        rows = base[name]
        expected = 240 if name == "train" else 80
        if len(rows) != expected or [sum(r["label"] == i for r in rows) for i in range(4)] != [expected // 4] * 4:
            raise ValueError(f"Unexpected {name} class counts")
        files = {r["file"] for r in rows}
        if len(files) != len(rows) or seen_files & files:
            raise ValueError("Duplicate source image across splits")
        seen_files |= files
        group = {r["group_id"] for r in rows}
        if any(group & previous for previous in groups):
            raise ValueError("Patient group crosses splits")
        groups.append(group)
        for row in rows:
            if Path(row["file"]).parts[0] not in CLASSES or CLASSES[Path(row["file"]).parts[0]] != row["label"]:
                raise ValueError(f"Class folder mismatch: {row['file']}")
            if row["patient_id"] is None and not row["group_id"].startswith("unknown:"):
                raise ValueError(f"Unknown patient grouping mismatch: {row['file']}")
    return base


def make_manifest(split_paths, checkpoint_paths):
    split = checked_splits(split_paths)
    root = Path(split["data_dir"]) / "Photos"
    result = {"schema": "feature-probe-036-v1", "class_to_idx": CLASSES,
              "data_dir": str(root), "grid_xyxy": GRID,
              "patient_map_sha256": split["patient_map_sha256"],
              "unknown_patient_policy": split["unknown_patient_policy"],
              "unknown_patient_independence_verified": False,
              "reference_split_sha256": [sha256(p) for p in split_paths],
              "reference_best_sha256": [sha256(p) for p in checkpoint_paths],
              "train": [], "val": [], "test_identity_only": []}
    for name in ("train", "val"):
        for row in split[name]:
            path = root / row["file"]
            if not path.is_file():
                raise FileNotFoundError(path)
            with Image.open(path) as image:
                if image.size != (2048, 1536):
                    raise ValueError(f"Unexpected image size {path}: {image.size}")
            result[name].append({**row, "image_sha256": sha256(path)})
    # The previously used test is read from the frozen split for identity checks only.
    result["test_identity_only"] = split["test"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", action="append", required=True)
    parser.add_argument("--checkpoint", action="append", required=True)
    args = parser.parse_args()
    if len(args.split) != 3 or len(args.checkpoint) != 3:
        parser.error("Exactly three --split and --checkpoint paths are required")
    manifest = make_manifest(args.split, args.checkpoint)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if json.loads(destination.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Existing manifest differs; refuse to overwrite")
    else:
        destination.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest verified: train={len(manifest['train'])}, val={len(manifest['val'])}, 12 patches/image")


if __name__ == "__main__":
    main()
