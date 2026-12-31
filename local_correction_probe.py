"""Experiment 041 preparation: frozen whole-image classifier plus learned local aggregation.

G/L paired batch. The same-seed 031/032 whole-image classifier stays frozen and its
logits are corrected by a small attention aggregator with a zero-initialized linear
correction layer. G feeds the whole-image 512 vector repeated 12 times; L feeds the
frozen 036 12-patch 512 vectors. Extraction of whole-image vectors/logits is real
inference and stays behind the batch commit decision; this module only defines the
frozen interfaces. Real fitting/execution needs the approval gate in the 041 plan.
"""
import argparse
import csv
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision import transforms

from feature_probe import (atomic_torch_save, cache_contract, canonical_sha,
                           check_cache, current_features, load_current_encoder)
from feature_probe_manifest import CLASSES, GRID, sha256
from image_preprocessing import resize_transform
from train import BACH_ORDINAL_RANKS, IMAGENET_MEAN, IMAGENET_STD, compute_metrics

ATTENTION_HIDDEN = 64
CORRECTOR_DIMS = (512, 4)


def whole_cache_contract(manifest, checkpoint_sha, precision="float32"):
    return {"schema": "feature-probe-041-whole-cache-v1",
            "manifest_sha256": canonical_sha(manifest),
            "checkpoint_sha256": checkpoint_sha,
            "encoder": "fusion-GAP-before-dropout-512 plus fc logits",
            "code_sha256": {name: sha256(Path(__file__).with_name(name)) for name in
                            ("local_correction_probe.py", "feature_probe.py", "model.py",
                             "model_factory.py", "image_preprocessing.py")},
            "torch_version": torch.__version__,
            "timm_version": __import__("timm").__version__,
            "torchvision_version": torchvision.__version__,
            "transform": "whole image Resize(384,stretch,bilinear); ToTensor; ImageNetNormalize",
            "precision": precision, "class_to_idx": CLASSES}


def check_whole_cache(path, row, split, contract):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (payload["row"] != row or payload["split"] != split
                or payload["contract_sha256"] != canonical_sha(contract)
                or tuple(payload["vector"].shape) != (512,)
                or tuple(payload["logits"].shape) != (4,)
                or payload["vector"].dtype != torch.float32
                or payload["logits"].dtype != torch.float32
                or not torch.isfinite(payload["vector"]).all()
                or not torch.isfinite(payload["logits"]).all()):
            raise ValueError("Whole cache identity, shape or values differ")
        return payload["vector"], payload["logits"]
    except (OSError, RuntimeError, KeyError, ValueError, EOFError, pickle.UnpicklingError):
        return None


def extract_whole(manifest, checkpoint, seed, cache_dir, device, pilot=False):
    if sha256(checkpoint) != manifest["reference_best_sha256"][seed]:
        raise ValueError("Checkpoint hash differs from frozen manifest")
    contract = whole_cache_contract(manifest, sha256(checkpoint))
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
                if check_whole_cache(path, row, split, contract) is not None:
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
                    batch = transform(image.convert("RGB")).unsqueeze(0).to(device)
                # current_features keeps the batch dimension: flatten to one 512 vector per image.
                vector = current_features(model, batch).float().cpu().reshape(-1)
                logits = model.fc(vector.to(device)).detach().float().cpu().reshape(-1)
                atomic_torch_save({"row": row, "split": split,
                                   "contract_sha256": canonical_sha(contract),
                                   "vector": vector, "logits": logits}, path)
                print(f"Saved {split}/{row['file']}", file=log, flush=True)
                if device.startswith("cuda"):
                    print(f"CUDA peak allocated bytes: {torch.cuda.max_memory_allocated()}",
                          file=log, flush=True)
    finally:
        log.close()


class CorrectionHead(torch.nn.Module):
    """Attention aggregation of 12 vectors into one, then a zero-initialized 4-class correction."""

    def __init__(self, dim=CORRECTOR_DIMS[0], hidden=ATTENTION_HIDDEN, classes=CORRECTOR_DIMS[1]):
        super().__init__()
        self.attention_v = torch.nn.Linear(dim, hidden)
        self.attention_u = torch.nn.Linear(hidden, 1)
        self.corrector = torch.nn.Linear(dim, classes)
        torch.nn.init.zeros_(self.corrector.weight)
        torch.nn.init.zeros_(self.corrector.bias)

    def forward(self, patches):
        scores = self.attention_u(torch.tanh(self.attention_v(patches)))
        weights = torch.softmax(scores, dim=1)
        aggregated = (weights * patches).sum(dim=1)
        return aggregated, self.corrector(aggregated)


def load_inputs(manifest, whole_dir, local_dir, whole_contract, local_contract, group):
    if group not in ("G", "L"):
        raise ValueError("Group must be G or L")
    data = {}
    for split in ("train", "val"):
        patches, logits, labels = [], [], []
        for row in manifest[split]:
            stem = Path(row["file"]).stem
            whole = check_whole_cache(whole_dir / split / (stem + ".pt"), row, split, whole_contract)
            if whole is None:
                raise ValueError(f"Missing or invalid whole cache: {stem}")
            vector, whole_logits = whole
            if group == "G":
                patch_vectors = vector.unsqueeze(0).repeat(len(GRID), 1)
            else:
                patch_vectors = check_cache(local_dir / split / (stem + ".pt"), row, split, local_contract)
                if patch_vectors is None:
                    raise ValueError(f"Missing or invalid local cache: {stem}")
            patches.append(patch_vectors)
            logits.append(whole_logits)
            labels.append(row["label"])
        if len(labels) != len(patches):
            raise ValueError("One label per original image violated")
        data[split] = (torch.stack(patches), torch.stack(logits), torch.tensor(labels, dtype=torch.long))
    return data


def fit(manifest, whole_dir, local_dir, seed, group, output_dir, epochs=100, resume=True):
    whole_dir, local_dir = Path(whole_dir), Path(local_dir)
    whole_contract = json.loads((whole_dir / "contract.json").read_text(encoding="utf-8"))
    local_contract = json.loads((local_dir / "contract.json").read_text(encoding="utf-8"))
    for name, contract in (("whole", whole_contract), ("local", local_contract)):
        if contract["manifest_sha256"] != canonical_sha(manifest):
            raise ValueError(f"{name} cache contract manifest mismatch")
        if contract["checkpoint_sha256"] != manifest["reference_best_sha256"][seed]:
            raise ValueError(f"{name} cache contract checkpoint mismatch")
    data = load_inputs(manifest, whole_dir, local_dir, whole_contract, local_contract, group)
    train_patches = data["train"][0].reshape(-1, CORRECTOR_DIMS[0])
    mean = train_patches.mean(dim=0)
    std = train_patches.std(dim=0, unbiased=False).clamp_min(1e-6)
    splits = {}
    for split in ("train", "val"):
        patches, logits, labels = data[split]
        splits[split] = ((patches - mean) / std, logits, labels)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    recipe = {"schema": "local-correction-head-v1", "seed": seed, "group": group,
              "whole_cache_contract": whole_contract, "local_cache_contract": local_contract,
              "epochs": epochs, "batch_size": 16, "optimizer": "AdamW", "lr": 0.001,
              "weight_decay": 0.0001, "min_lr": 0.00001, "selection": "raw_val_macro_auc",
              "attention_hidden": ATTENTION_HIDDEN, "corrector": "zero_init_linear_512_to_4",
              "normalization": "train_patch_mean_std_population_clamp_1e-6",
              "whole_logits_unnormalized": True}
    recipe_path = output_dir / "recipe.json"
    if recipe_path.exists() and json.loads(recipe_path.read_text(encoding="utf-8")) != recipe:
        raise ValueError("Training recipe changed")
    if not recipe_path.exists():
        recipe_path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    head = CorrectionHead()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    start, best_auc = 0, -float("inf")
    last_path = output_dir / "last.pt"
    if last_path.exists():
        if not resume:
            raise ValueError("Existing last.pt must be resumed")
        previous = torch.load(last_path, map_location="cpu", weights_only=False)
        if (previous["recipe"] != recipe or not torch.equal(previous["mean"], mean)
                or not torch.equal(previous["std"], std)):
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
    train_x, train_logits, train_y = splits["train"]
    val_x, val_logits, val_y = splits["val"]
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_loss", "val_auc", "val_macro_f1", "lr"])
        for epoch in range(start, epochs):
            head.train()
            order = torch.randperm(len(train_y))
            total_loss = 0.0
            for ids in order.split(16):
                optimizer.zero_grad(set_to_none=True)
                correction = head(train_x[ids])[1]
                loss = torch.nn.functional.cross_entropy(train_logits[ids] + correction, train_y[ids])
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(ids)
            head.eval()
            with torch.no_grad():
                probs = (val_logits + head(val_x)[1]).softmax(dim=1).numpy()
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
    parser.add_argument("mode", choices=["extract-whole", "fit"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--seed", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--group", choices=["G", "L"])
    parser.add_argument("--whole-cache-dir")
    parser.add_argument("--local-cache-dir")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pilot", action="store_true",
                        help="Extract only the first training image for a resource check")
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if manifest["schema"] != "feature-probe-036-v1":
        raise ValueError("Wrong manifest schema")
    if args.mode == "extract-whole":
        if not args.checkpoint or not args.whole_cache_dir:
            parser.error("extract-whole requires --checkpoint and --whole-cache-dir")
        extract_whole(manifest, args.checkpoint, args.seed, args.whole_cache_dir,
                      args.device, args.pilot)
    else:
        if not (args.group and args.whole_cache_dir and args.local_cache_dir and args.output_dir):
            parser.error("fit requires --group, --whole-cache-dir, --local-cache-dir, --output-dir")
        fit(manifest, args.whole_cache_dir, args.local_cache_dir, args.seed,
            args.group, args.output_dir)


if __name__ == "__main__":
    main()
