# -*- coding: utf-8 -*-
"""实验配方合同：由实际运行参数生成规范化配方，并在训练前与冻结方案逐字段比较。

动机（2026-10-29，方案 docs/superpowers/plans/2026-10-28-experiment-integrity-and-next-model.md）：
台账叙述与实际命令行参数曾出现系统性偏离（029 实际 min_lr=1e-5 被记为 2e-6，
导致 031 的"同配方三种子复现"归因错误）。仅修正文档不能防止复发，故合同必须由
实际 args 生成，而不是抄自叙述。

约定：
- training_contract(args) 只纳入影响训练计算的字段；输出路径、设备、日志频率等
  被排除（三 seed 复现只允许 seed 与输出位置不同）。
- 初始化来源用 init_from_sha256（内容摘要）而非路径：路径不同但源权重相同不算
  初始化改变。
- 划分用内容摘要（bach_split 清单的规范化 JSON SHA256）；split_reference 等
  路径字段被排除。
- contract_diff 返回逐字段差异，可读、可定位，不允许只报"哈希不同"。
"""

import hashlib
import json

CONTRACT_VERSION = 3

# 纳入合同的字段（按类别分组，见模块 docstring）。
CONTRACT_FIELDS = (
    # 结构与非参数配置
    "model_variant", "vit_variant", "fusion_dim", "dropout", "se_ratio",
    # 类别索引与数据布局语义
    "num_classes", "class_labels", "data_layout", "pid_scheme",
    # 划分摘要与划分参数（无清单时仍可比较声明的划分方式）
    "split_sha256", "split_seed", "val_ratio", "test_ratio",
    # 初始化
    "pretrained", "init_from_sha256",
    # 输入与预处理
    "input_size", "resize_mode",
    # 优化器与完整学习率日程（batch_size 改变每轮优化步数与有效正则，必须纳入）
    "batch_size", "epochs", "lr", "min_lr", "weight_decay",
    "warmup_epochs", "vit_lr_scale",
    # 数值精度与数据加载并行度（v2 纳入：AMP 影响数值口径，workers 影响
    # 增强随机流与续训可比性；见方案任务3）
    "amp", "workers",
    # LP-FT 两阶段（v3 纳入：阶段边界与头学习率改变训练计算）
    "lp_head_epochs", "lp_head_lr",
    # 损失
    "label_smoothing", "class_weights", "loss",
    # 来源级逐图损失权重（v2 纳入：权重向量摘要防止静默改动）
    "source_weight_alpha", "source_weights_sha256",
    # 增强
    "mixup", "cutmix", "stain_aug_prob", "stain_h_lo", "stain_h_hi",
    "stain_e_lo", "stain_e_hi",
    # EMA 与选模口径
    "ema_decay", "selection_policy", "selection_weight_source",
    # 随机性（三 seed 复现时列入 allowed_fields）
    "seed",
)

_MISSING = object()


def _canonical_sha256(obj):
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def training_contract(args):
    """由实际运行参数（dict）生成规范化配方合同。接受 vars(args) 或 checkpoint 内 args。"""
    if not isinstance(args, dict):
        args = vars(args)
    contract = {"contract_version": CONTRACT_VERSION}
    for key in CONTRACT_FIELDS:
        contract[key] = args.get(key)
    split_manifest = args.get("bach_split")
    if isinstance(split_manifest, dict):
        contract["split_sha256"] = _canonical_sha256(split_manifest)
    if args.get("partition_sha256"):
        contract["partition_sha256"] = args["partition_sha256"]
    # 归一化数值类型，防止 2e-05 与 "2e-05" 或 numpy 标量造成假差异。
    for key, value in list(contract.items()):
        if isinstance(value, float):
            contract[key] = float(value)
        elif hasattr(value, "item") and not isinstance(value, (str, bytes)):
            try:
                contract[key] = value.item()
            except ValueError:
                pass
    return contract


def contract_diff(expected, actual, allowed_fields=()):
    """逐字段比较两份合同。

    返回 {"diffs": {字段: {"expected","actual"}}, "violations": 同结构但排除
    allowed_fields}。三 seed 复现允许 (seed,)；单因素对照仅允许预登记字段。
    """
    allowed = set(allowed_fields)
    diffs = {}
    for key in sorted(set(expected) | set(actual)):
        e = expected.get(key, _MISSING)
        a = actual.get(key, _MISSING)
        if e is _MISSING or a is _MISSING or e != a:
            diffs[key] = {"expected": None if e is _MISSING else e,
                          "actual": None if a is _MISSING else a,
                          "only_in": ("expected" if a is _MISSING else
                                      "actual" if e is _MISSING else None)}
    violations = {k: v for k, v in diffs.items() if k not in allowed}
    return {"diffs": diffs, "violations": violations}


def format_diff(diff_result):
    """把 contract_diff 结果渲染成可读多行文本。"""
    lines = []
    for key, item in sorted(diff_result["diffs"].items()):
        mark = "违规" if key in diff_result["violations"] else "允许"
        lines.append(f"[{mark}] {key}: 期望={item['expected']!r} 实际={item['actual']!r}")
    return "\n".join(lines) if lines else "（合同完全一致）"


def assert_contract(frozen, actual_args, allowed_fields=()):
    """训练前核对：实际配置与冻结方案不一致（排除 allowed_fields）即报错。

    frozen 可以是合同 dict，或 {"contract": {...}, "allowed_fields": [...]} 结构
    （冻结方案文件）。返回实际合同，供写入 checkpoint。
    """
    allowed = list(allowed_fields)
    if isinstance(frozen, dict) and "contract" in frozen:
        allowed = sorted(set(allowed) | set(frozen.get("allowed_fields") or ()))
        frozen = frozen["contract"]
    actual = training_contract(actual_args)
    result = contract_diff(frozen, actual, allowed)
    if result["violations"]:
        raise ValueError("实验配方与冻结方案不一致，禁止开始训练：\n"
                         + format_diff({"diffs": result["violations"],
                                         "violations": result["violations"]}))
    return actual


def legacy_resume_diff(stored_args, current_args):
    """旧 checkpoint（未保存 recipe_contract）续训时从存储 args 重建合同比对。

    规则：旧 args 中不存在的字段跳过并记录（不猜测旧实验的取值），其余字段
    逐项比较；不存在"允许改变"的字段——同一实验续训必须配方完全一致。
    """
    stored = training_contract(stored_args)
    current = training_contract(current_args)
    diffs, skipped = {}, []
    for key in sorted(set(stored) | set(current)):
        if key == "contract_version":
            continue
        if key in ("split_sha256", "partition_sha256"):
            if stored.get(key) is None and current.get(key) is not None:
                skipped.append(key)  # 旧清单缺该来源信息，不猜测
                continue
        elif key not in (stored_args if isinstance(stored_args, dict) else {}):
            skipped.append(key)
            continue
        if stored.get(key) != current.get(key):
            diffs[key] = {"expected": stored.get(key), "actual": current.get(key),
                          "only_in": None}
    return {"diffs": diffs, "violations": dict(diffs), "skipped": skipped}


def backfill_stored_contract(stored_contract, stored_args):
    """旧版本（v1）保存合同缺字段时，从断点实际记录的 args 回填。

    只回填 stored_args 里确有记录的字段（规范化后取值），不猜默认值；
    双方都缺失的字段保持缺失，由 contract_diff 报违规交人工处理。
    回填完成后把 contract_version 提升到当前版本，避免版本字段本身
    造成假差异。"""
    if stored_contract.get("contract_version") == CONTRACT_VERSION:
        return stored_contract
    args = stored_args if isinstance(stored_args, dict) else vars(stored_args)
    rebuilt = training_contract(args)
    filled = dict(stored_contract)
    for key in CONTRACT_FIELDS:
        if key not in filled and key in args:
            filled[key] = rebuilt[key]
    filled["contract_version"] = CONTRACT_VERSION
    return filled


def contract_from_checkpoint(path):
    """从实际 checkpoint 读取保存的 args 并重建合同（台账由产物生成，不抄叙述）。"""
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    args = payload.get("args") or {}
    # train.py 实际保存的键名是 recipe_contract_state
    # （recipe_contract 是 CLI 传入的冻结方案路径字段，不能混用）。
    stored = args.get("recipe_contract_state")
    if isinstance(stored, dict):
        return stored
    return training_contract(args)
