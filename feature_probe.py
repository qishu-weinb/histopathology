"""Frozen 036 A features and whole-image linear probe. Real execution needs approval gate."""
import argparse
import csv
import hashlib
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import timm
import torch
import torchvision
from PIL import Image
from torchvision import transforms

from feature_probe_manifest import CLASSES, GRID, sha256
from image_preprocessing import resize_transform
from model_factory import build_model
from train import BACH_ORDINAL_RANKS, IMAGENET_MEAN, IMAGENET_STD, compute_metrics


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_current_encoder(checkpoint, device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    args = payload["args"]
    expected = {"data_layout": "bach-whole", "model_variant": "fusion",
                "num_classes": 4, "fusion_dim": 512, "input_size": 384,
                "resize_mode": "stretch", "ordinal": False}
    for key, value in expected.items():
        if args.get(key, False if key == "ordinal" else None) != value:
            raise ValueError(f"Incompatible reference checkpoint {key}")
    if args.get("class_labels") != list(CLASSES):
        raise ValueError("Checkpoint class order mismatch")
    model = build_model(num_classes=4, fusion_dim=512,
                        dropout=args["dropout"], se_ratio=args["se_ratio"],
                        pretrained=False, vit_variant=args["vit_variant"],
                        ordinal=False, model_variant="fusion")
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    model.requires_grad_(False)
    return model


def current_features(model, batch):
    captured = []
    hook = model.gap.register_forward_hook(lambda _m, _i, out: captured.append(out.flatten(1)))
    try:
        with torch.inference_mode():
            logits = model(batch)
    finally:
        hook.remove()
    if len(captured) != 1 or captured[0].shape[1] != 512:
        raise ValueError("Unexpected fusion GAP output")
    if not torch.allclose(model.fc(captured[0]), logits, rtol=1e-5, atol=1e-5):
        raise ValueError("Feature adapter differs from reference logits")
    return captured[0]


def cache_contract(manifest, checkpoint_sha, precision="float32", patch_batch=2):
    return {"schema": "feature-probe-A-cache-v1", "manifest_sha256": canonical_sha(manifest),
            "checkpoint_sha256": checkpoint_sha, "encoder": "fusion-GAP-before-dropout-512",
            "code_sha256": {name: sha256(Path(__file__).with_name(name)) for name in
                            ("feature_probe.py", "model.py", "model_factory.py", "image_preprocessing.py")},
            "torch_version": torch.__version__,
            "timm_version": timm.__version__, "torchvision_version": torchvision.__version__,
            "transform": "512-crop; Resize(384,stretch,bilinear); ToTensor; ImageNetNormalize",
            "precision": precision, "patch_batch": patch_batch,
            "class_to_idx": CLASSES, "grid_xyxy": GRID}


def check_cache(path, row, split, contract):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (payload["row"] != row or payload["split"] != split
                or payload["contract_sha256"] != canonical_sha(contract)
                or tuple(payload["features"].shape) != (12, 512)
                or payload["features"].dtype != torch.float32
                or not torch.isfinite(payload["features"]).all()):
            raise ValueError("Cache identity, shape or values differ")
        return payload["features"]
    except (OSError, RuntimeError, KeyError, ValueError, EOFError, pickle.UnpicklingError):
        return None


def extract(manifest, checkpoint, seed, cache_dir, device, patch_batch=2, pilot=False):
    if patch_batch < 1:
        raise ValueError("patch_batch must be positive")
    if sha256(checkpoint) != manifest["reference_best_sha256"][seed]:
        raise ValueError("Checkpoint hash differs from frozen manifest")
    contract = cache_contract(manifest, sha256(checkpoint), patch_batch=patch_batch)
    cache_dir = Path(cache_dir)
    existing = cache_dir / "contract.json"
    if existing.exists() and json.loads(existing.read_text(encoding="utf-8")) != contract:
        raise ValueError("Cache directory belongs to another contract")
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not existing.exists():
        existing.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    attempt = 0
    while (cache_dir / f"extract_attempt_{attempt:03d}.log").exists():
        attempt += 1
    log = (cache_dir / f"extract_attempt_{attempt:03d}.log").open("x", encoding="utf-8")
    model = None
    transform = transforms.Compose([resize_transform(384, "stretch"),
                                    transforms.ToTensor(),
                                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    try:
        for split in (("train",) if pilot else ("train", "val")):
            for row in (manifest[split][:1] if pilot else manifest[split]):
                path = cache_dir / split / (Path(row["file"]).stem + ".pt")
                if check_cache(path, row, split, contract) is not None:
                    continue
                if path.exists():
                    print(f"Recomputing damaged cache: {path}", file=log, flush=True)
                image_path = Path(manifest["data_dir"]) / row["file"]
                if sha256(image_path) != row["image_sha256"]:
                    raise ValueError(f"Image changed: {image_path}")
                if model is None:
                    model = load_current_encoder(checkpoint, device)
                with Image.open(image_path) as image:
                    if image.size != (2048, 1536):
                        raise ValueError(f"Image size changed: {image_path}")
                    patches = [transform(image.crop(box).convert("RGB")) for box in GRID]
                features = []
                for offset in range(0, 12, patch_batch):
                    batch = torch.stack(patches[offset:offset + patch_batch]).to(device)
                    features.append(current_features(model, batch).cpu())
                tensor = torch.cat(features).float()
                if tensor.shape != (12, 512) or not torch.isfinite(tensor).all():
                    raise ValueError("Invalid extracted features")
                atomic_torch_save({"row": row, "split": split,
                                   "contract_sha256": canonical_sha(contract),
                                   "features": tensor}, path)
                print(f"Saved {split}/{row['file']}", file=log, flush=True)
                if device.startswith("cuda"):
                    print(f"CUDA peak allocated bytes: {torch.cuda.max_memory_allocated()}",
                          file=log, flush=True)
    finally:
        log.close()


def aggregate_cache(manifest, cache_dir, contract, split):
    vectors, labels = [], []
    for row in manifest[split]:
        path = Path(cache_dir) / split / (Path(row["file"]).stem + ".pt")
        features = check_cache(path, row, split, contract)
        if features is None:
            raise ValueError(f"Missing or invalid cache: {path}")
        vectors.append(features.mean(dim=0))
        labels.append(row["label"])
    return torch.stack(vectors), torch.tensor(labels, dtype=torch.long)


def train_statistics(train_vectors):
    mean = train_vectors.mean(dim=0)
    std = train_vectors.std(dim=0, unbiased=False).clamp_min(1e-6)
    return mean, std


def fit(manifest, cache_dir, seed, output_dir, epochs=100, resume=True):
    contract_path = Path(cache_dir) / "contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract["manifest_sha256"] != canonical_sha(manifest) or contract["checkpoint_sha256"] != manifest["reference_best_sha256"][seed]:
        raise ValueError("Cache contract mismatch")
    train_x, train_y = aggregate_cache(manifest, cache_dir, contract, "train")
    val_x, val_y = aggregate_cache(manifest, cache_dir, contract, "val")
    mean, std = train_statistics(train_x)
    train_x, val_x = (train_x - mean) / std, (val_x - mean) / std
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    recipe = {"schema": "feature-probe-head-v1", "seed": seed, "cache_contract": contract,
              "epochs": epochs, "batch_size": 16, "optimizer": "AdamW", "lr": 0.001,
              "weight_decay": 0.0001, "min_lr": 0.00001, "selection": "raw_val_macro_auc",
              "normalization": "train_aggregate_mean_std_population_clamp_1e-6"}
    recipe_path = output_dir / "recipe.json"
    if recipe_path.exists() and json.loads(recipe_path.read_text(encoding="utf-8")) != recipe:
        raise ValueError("Training recipe changed")
    if not recipe_path.exists():
        recipe_path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    head = torch.nn.Linear(512, 4)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    start, best_auc = 0, -float("inf")
    last_path = output_dir / "last.pt"
    if last_path.exists():
        if not resume:
            raise ValueError("Existing last.pt must be resumed")
        previous = torch.load(last_path, map_location="cpu", weights_only=False)
        if previous["recipe"] != recipe or not torch.equal(previous["mean"], mean) or not torch.equal(previous["std"], std):
            raise ValueError("Resume contract/statistics differ")
        head.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        torch.set_rng_state(previous["torch_rng"])
        random.setstate(previous["python_rng"])
        np.random.set_state(previous["numpy_rng"])
        start, best_auc = previous["epoch"] + 1, previous["best_auc"]
        if not (output_dir / "best.pt").is_file():
            raise ValueError("Resume checkpoint exists but best.pt is missing")
    if start >= epochs:
        return
    attempt = 0
    while (output_dir / f"attempt_{attempt:03d}.csv").exists():
        attempt += 1
    csv_path = output_dir / f"attempt_{attempt:03d}.csv"
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_loss", "val_auc", "val_macro_f1", "lr"])
        for epoch in range(start, epochs):
            head.train()
            order = torch.randperm(len(train_y))
            total_loss = 0.0
            for ids in order.split(16):
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(head(train_x[ids]), train_y[ids])
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(ids)
            head.eval()
            with torch.no_grad():
                probs = head(val_x).softmax(dim=1).numpy()
            metrics = compute_metrics(val_y.numpy(), probs, ordinal_ranks=BACH_ORDINAL_RANKS)
            lr = optimizer.param_groups[0]["lr"]
            writer.writerow([epoch, total_loss / len(train_y), metrics["auc"], metrics["macro_f1"], lr])
            stream.flush()
            if metrics["auc"] > best_auc:
                best_auc = metrics["auc"]
                atomic_torch_save({"model": head.state_dict(), "epoch": epoch,
                                   "best_auc": best_auc, "mean": mean, "std": std,
                                   "recipe": recipe, "val_probs": probs,
                                   "val_labels": val_y.numpy()}, output_dir / "best.pt")
            scheduler.step()
            atomic_torch_save({"model": head.state_dict(), "optimizer": optimizer.state_dict(),
                               "scheduler": scheduler.state_dict(), "epoch": epoch,
                               "best_auc": best_auc, "mean": mean, "std": std,
                               "torch_rng": torch.get_rng_state(),
                               "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                               "recipe": recipe}, last_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["extract", "fit"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--seed", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--patch-batch", type=int, default=2)
    parser.add_argument("--pilot", action="store_true",
                        help="Extract only the first training image for a resource check")
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if manifest["schema"] != "feature-probe-036-v1":
        raise ValueError("Wrong manifest schema")
    if args.mode == "extract":
        if not args.checkpoint:
            parser.error("--checkpoint is required for extraction")
        extract(manifest, args.checkpoint, args.seed, args.cache_dir,
                args.device, args.patch_batch, args.pilot)
    else:
        if not args.output_dir:
            parser.error("--output-dir is required for fitting")
        fit(manifest, args.cache_dir, args.seed, args.output_dir)


if __name__ == "__main__":
    main()
