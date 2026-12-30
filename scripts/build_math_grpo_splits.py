#!/usr/bin/env python3
"""从 MATH train 中构造 Level 2–4 在线 GRPO 训练集与独立 MATH-dev 验证集。

数据纪律：
- 仅读取公开 MATH train（data/raw/math/train.jsonl），严禁触碰 MATH test / MATH-500；
- 仅保留 Level 2 / Level 3 / Level 4 且题面、标准答案非空的样本；
- 默认排除 E1-Mix 已用于 SFT 的 MATH 题目（data/processed/sft/gsm8k-math-mix-train.jsonl），
  保证 GRPO 训练集与 MATH-dev 验证集均未被 E1-Mix 在 SFT 阶段见过；
- 若存在 data/processed/sft/math-dev.raw.jsonl，则 MATH-dev 从该保留 dev 池中分层抽取，
  同时将该池全部排除出 GRPO 训练集，避免与历史 MATH SFT dev 产生任何交集；
- 按 7 学科 × 3 难度（21 层）等比例分层抽样并固定 seed，输出 raw JSONL 格式，
  可直接供 scripts/train_grpo.py 与 scripts/evaluate_model.py 读取。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from math_posttrain.data import read_jsonl, write_jsonl  # noqa: E402

DEFAULT_LEVELS = ("Level 2", "Level 3", "Level 4")


def _extract_id_set(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {str(row["id"]) for row in read_jsonl(path) if "id" in row}


def _clean_raw_row(row: dict) -> dict:
    return {
        "id": str(row["id"]),
        "question": str(row["question"]),
        "answer": str(row["answer"]),
        "solution": row.get("solution"),
        "category": row.get("category"),
        "level": row.get("level"),
    }


def filter_math_pool(
    rows: list[dict],
    *,
    levels: set[str],
    exclude_ids: set[str] | None = None,
) -> list[dict]:
    """筛选指定难度、题面与答案非空、且不在排除集中的样本，并按 id 去重。"""
    excluded = exclude_ids or set()
    seen: set[str] = set()
    kept: list[dict] = []
    for row in rows:
        qid = str(row.get("id", "")).strip()
        question = row.get("question")
        answer = row.get("answer")
        level = str(row.get("level", ""))
        if not qid or qid in excluded or qid in seen:
            continue
        if level not in levels:
            continue
        if not isinstance(question, str) or not question.strip():
            continue
        if not isinstance(answer, str) or not answer.strip():
            continue
        seen.add(qid)
        kept.append(_clean_raw_row(row))
    return kept


def stratified_sample_exact(rows: list[dict], target: int, rng: random.Random) -> list[dict]:
    """按 (category, level) 等比例分层抽样，采用最大余数法精确命中 target。"""
    if target < 0:
        raise ValueError(f"target must be >= 0, got {target}")
    if target == 0:
        return []
    if target > len(rows):
        raise ValueError(f"requested {target} rows, but pool only has {len(rows)}")
    if target == len(rows):
        out = list(rows)
        rng.shuffle(out)
        return out

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        key = (str(row.get("category", "")), str(row.get("level", "")))
        groups[key].append(row)

    total = len(rows)
    quotas: dict[tuple[str, str], int] = {}
    remainders: list[tuple[float, tuple[str, str]]] = []
    for key in sorted(groups):
        exact = len(groups[key]) * target / total
        base = int(exact)
        quotas[key] = base
        remainders.append((exact - base, key))

    allocated = sum(quotas.values())
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _, key in remainders:
        if allocated >= target:
            break
        if quotas[key] < len(groups[key]):
            quotas[key] += 1
            allocated += 1

    selected: list[dict] = []
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda row: row["id"])
        rng.shuffle(items)
        selected.extend(items[: quotas[key]])

    rng.shuffle(selected)
    if len(selected) != target:
        raise RuntimeError(f"stratified allocation mismatch: expected {target}, got {len(selected)}")
    return selected


def build_math_grpo_splits(
    raw_train_path: Path,
    *,
    train_size: int = 800,
    dev_size: int = 200,
    levels: tuple[str, ...] = DEFAULT_LEVELS,
    exclude_paths: list[Path] | None = None,
    dev_pool_path: Path | None = None,
    seed: int = 42,
) -> tuple[list[dict], list[dict], dict]:
    """构建互不相交的 MATH Level 2–4 GRPO 训练集与 MATH-dev 验证集。"""
    rng = random.Random(seed)
    level_set = set(levels)
    raw_rows = read_jsonl(raw_train_path)
    raw_ids = {str(r["id"]) for r in raw_rows}

    excluded_ids: set[str] = set()
    used_exclude_paths: list[str] = []
    for path in exclude_paths or []:
        if path.exists():
            excluded_ids |= _extract_id_set(path)
            used_exclude_paths.append(str(path))

    if dev_pool_path is not None and dev_pool_path.exists():
        dev_pool_rows = read_jsonl(dev_pool_path)
        dev_pool_all_ids = {str(r["id"]) for r in dev_pool_rows}
        outside_raw = dev_pool_all_ids - raw_ids
        if outside_raw:
            raise ValueError(f"dev_pool contains {len(outside_raw)} ids outside raw_train")
        dev_candidates = filter_math_pool(dev_pool_rows, levels=level_set, exclude_ids=excluded_ids)
        dev_rows = stratified_sample_exact(dev_candidates, dev_size, rng)
        # 将整个历史 dev 池排除出 GRPO 训练集，避免任何泄漏到既有 dev 集合
        train_candidates = filter_math_pool(
            raw_rows, levels=level_set, exclude_ids=excluded_ids | dev_pool_all_ids
        )
        train_rows = stratified_sample_exact(train_candidates, train_size, rng)
    else:
        pool = filter_math_pool(raw_rows, levels=level_set, exclude_ids=excluded_ids)
        dev_rows = stratified_sample_exact(pool, dev_size, rng)
        dev_ids = {r["id"] for r in dev_rows}
        train_candidates = [r for r in pool if r["id"] not in dev_ids]
        train_rows = stratified_sample_exact(train_candidates, train_size, rng)

    train_ids = {r["id"] for r in train_rows}
    dev_ids = {r["id"] for r in dev_rows}
    if len(train_ids) != len(train_rows) or len(dev_ids) != len(dev_rows):
        raise RuntimeError("duplicate ids detected in split output")
    if train_ids & dev_ids:
        raise RuntimeError("train and dev splits overlap")
    if (train_ids | dev_ids) & excluded_ids:
        raise RuntimeError("split overlaps with excluded ids")
    if not (train_ids <= raw_ids and dev_ids <= raw_ids):
        raise RuntimeError("split contains ids outside raw_train")

    stats = {
        "seed": seed,
        "levels": sorted(level_set),
        "raw_train_total": len(raw_rows),
        "excluded_files": used_exclude_paths,
        "excluded_id_count": len(excluded_ids),
        "dev_pool": str(dev_pool_path) if dev_pool_path and dev_pool_path.exists() else None,
        "train": {
            "count": len(train_rows),
            "by_level": dict(sorted(Counter(r["level"] for r in train_rows).items())),
            "by_category": dict(sorted(Counter(r["category"] for r in train_rows).items())),
            "strata_covered": len({(r["category"], r["level"]) for r in train_rows}),
        },
        "dev": {
            "count": len(dev_rows),
            "by_level": dict(sorted(Counter(r["level"] for r in dev_rows).items())),
            "by_category": dict(sorted(Counter(r["category"] for r in dev_rows).items())),
            "strata_covered": len({(r["category"], r["level"]) for r in dev_rows}),
        },
        "overlaps": {
            "train_vs_dev": len(train_ids & dev_ids),
            "train_vs_excluded": len(train_ids & excluded_ids),
            "dev_vs_excluded": len(dev_ids & excluded_ids),
        },
    }
    return train_rows, dev_rows, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="构造 MATH Level 2–4 GRPO 训练集与独立 MATH-dev 验证集")
    parser.add_argument("--raw-train", type=Path, default=REPO_ROOT / "data/raw/math/train.jsonl")
    parser.add_argument(
        "--exclude-file",
        type=Path,
        action="append",
        default=None,
        help="需要排除的题目文件（可重复传入）；默认排除 data/processed/sft/gsm8k-math-mix-train.jsonl",
    )
    parser.add_argument(
        "--no-default-exclude",
        action="store_true",
        help="不自动排除 E1-Mix 训练集（仅在无 E1-Mix 对照实验时使用）",
    )
    parser.add_argument(
        "--dev-pool",
        type=Path,
        default=REPO_ROOT / "data/processed/sft/math-dev.raw.jsonl",
        help="可选保留 dev 池；存在时从中抽取 MATH-dev 并将整池排除出 GRPO 训练集",
    )
    parser.add_argument("--levels", default="Level 2,Level 3,Level 4")
    parser.add_argument("--train-size", type=int, default=800)
    parser.add_argument("--dev-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--train-output",
        type=Path,
        default=REPO_ROOT / "data/processed/math/grpo_l24_train.jsonl",
    )
    parser.add_argument(
        "--dev-output",
        type=Path,
        default=REPO_ROOT / "data/processed/math/grpo_l24_dev.jsonl",
    )
    args = parser.parse_args()

    exclude_paths = list(args.exclude_file or [])
    default_mix = REPO_ROOT / "data/processed/sft/gsm8k-math-mix-train.jsonl"
    if not args.no_default_exclude and not exclude_paths and default_mix.exists():
        exclude_paths.append(default_mix)

    levels = tuple(item.strip() for item in args.levels.split(",") if item.strip())
    dev_pool = args.dev_pool if args.dev_pool and args.dev_pool.exists() else None

    train_rows, dev_rows, stats = build_math_grpo_splits(
        args.raw_train,
        train_size=args.train_size,
        dev_size=args.dev_size,
        levels=levels,
        exclude_paths=exclude_paths,
        dev_pool_path=dev_pool,
        seed=args.seed,
    )
    write_jsonl(args.train_output, train_rows)
    write_jsonl(args.dev_output, dev_rows)
    stats["train_output"] = str(args.train_output)
    stats["dev_output"] = str(args.dev_output)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
