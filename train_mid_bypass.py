"""037 isolated training entrypoint, reusing train.py without altering legacy routes."""
import copy
import json
from pathlib import Path
from unittest.mock import patch

import experiment_contract as ec
import train
from experiment_io import file_sha256, write_new_json
from mid_bypass_model import MidBypassFusion, VARIANT

SOURCE_028_SHA256 = "87dee56d8a04194223e385c2693d0cfccd407f46c0c3795960d8a18e2776a8f7"


def metadata(model):
    if not isinstance(model, MidBypassFusion):
        raise TypeError("037 requires MidBypassFusion")
    return {"model_variant": VARIANT,
            "architecture_version": model.architecture_version,
            "effective_config": model.initialization_config,
            "initialization": "bracs028-fusion-plus-zero-mid-bypass"}


def validate_options(args):
    expected = {
        "data_layout": "bach-whole", "num_classes": 4,
        "input_size": 384, "resize_mode": "stretch",
        "fusion_dim": 512, "dropout": 0.5, "se_ratio": 32,
        "vit_variant": "mobilevit_xxs", "pretrained": False,
        "epochs": 50, "batch_size": 16, "lr": 2e-5, "min_lr": 2e-6,
        "weight_decay": 1e-4, "warmup_epochs": 0, "vit_lr_scale": 1.0,
        "label_smoothing": 0.0, "mixup": 0.0, "cutmix": 0.0,
        "ema_decay": 0.0, "class_weights": "none", "workers": 2,
        "validation_only": True, "tta": False, "amp": True,
        "val_ratio": 0.2, "test_ratio": 0.2, "split_seed": 0,
        "unknown_patient_policy": "singleton", "source_weight_alpha": 0.0,
        "lp_head_epochs": 0, "stain_aug_prob": 0.0,
    }
    for key, value in expected.items():
        if getattr(args, key) != value:
            raise ValueError(f"037 frozen option {key}: expected {value!r}, got {getattr(args, key)!r}")
    if args.seed not in (0, 1, 2) or not args.patient_map or not args.split_reference:
        raise ValueError("037 requires seed0/1/2, patient map and frozen split reference")
    if not args.init_from or not Path(args.init_from).is_file():
        raise ValueError("037 requires the 028 source checkpoint")
    if file_sha256(args.init_from) != SOURCE_028_SHA256:
        raise ValueError("037 source checkpoint differs from frozen BRACS 028 best.pt")
    if not args.prepare_only and not args.recipe_contract:
        raise ValueError("037 training requires a prepared recipe contract")
    if not args.prepare_only:
        plan_path = Path(__file__).resolve().parent / ".scratch/feature-probe-037/plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        names = ("mid_bypass_model.py", "train_mid_bypass.py", "train.py",
                 "model.py", "model_factory.py", "experiment_contract.py")
        current = {name: file_sha256(Path(__file__).resolve().parent / name)
                   for name in names}
        if current != plan["code_sha256"]:
            raise ValueError("037 source code differs from frozen plan")
        if file_sha256(args.recipe_contract) != plan["recipe_contract_sha256_by_seed"][str(args.seed)]:
            raise ValueError("037 recipe contract differs from frozen plan")
        if file_sha256(args.split_reference) != plan["reference_split_sha256"]:
            raise ValueError("037 split reference differs from frozen plan")
    args.model_variant = VARIANT


def run(args):
    validate_options(args)
    original_validate_init = train.validate_init_from
    original_hashes = train.training_code_hashes

    def validate_028(runtime_args, payload, source):
        source_args = payload.get("args", {})
        if source_args.get("data_layout") != "bracs" or source_args.get("model_variant") != "fusion":
            raise ValueError("037 source must be the BRACS 028 fusion checkpoint")
        copy_args = copy.copy(runtime_args)
        copy_args.model_variant = "fusion"
        return original_validate_init(copy_args, payload, source)

    def code_hashes():
        hashes = original_hashes()
        root = Path(__file__).resolve().parent
        hashes.update({name: file_sha256(root / name) for name in
                       ("mid_bypass_model.py", "train_mid_bypass.py")})
        return hashes

    def build_037(**kwargs):
        if kwargs.pop("model_variant") != VARIANT:
            raise ValueError("037 wrapper routed to the wrong model")
        return MidBypassFusion(**kwargs)

    with patch.object(train, "build_configured_model", build_037), \
         patch.object(train, "validate_init_from", validate_028), \
         patch.object(train, "model_metadata", metadata), \
         patch.object(train, "training_code_hashes", code_hashes), \
         patch.object(train, "AUDITED_VARIANTS", (*train.AUDITED_VARIANTS, VARIANT)):
        train.run_training(args)

    if args.prepare_only:
        # All values are obtained from the real prepared split and parsed options.
        args.selection_weight_source = "raw"
        args.selection_policy = train.selection_policy(args.data_layout)
        args.init_from_sha256 = file_sha256(args.init_from)
        contract = ec.training_contract(vars(args))
        path = Path(args.ckpt_dir) / "recipe_contract.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != contract:
                raise ValueError("Existing 037 recipe contract differs")
        elif Path(write_new_json(path, contract)).resolve() != path.resolve():
            raise ValueError("Another process created the 037 recipe contract")
        print(f"037 prepared contract: {path}", flush=True)


def main():
    args = train.parse_args()
    run(args)


if __name__ == "__main__":
    main()
