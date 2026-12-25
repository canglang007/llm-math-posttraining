#!/usr/bin/env python3
"""构造 GSM8K + MATH 混合分布 SFT 训练集（E1-Mix 闭环实验）。

设计目标：
- 验证在相同 LoRA 配置与 400 步训练预算下，混入 MATH 长 CoT 是否能在保持 GSM8K
  域内准确率的同时，缓解单分布 SFT 带来的 MATH-500 跨分布长度坍缩与准确率暴跌。
- 严格数据纪律：仅使用 train 切分，按 7 学科 × 5 难度分层抽样 MATH，seed=42 可复现。
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def stratified_sample(rows: list[dict], target: int, rng: random.Random) -> list[dict]:
    if target >= len(rows):
        out = list(rows)
        rng.shuffle(out)
        return out
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(str(row.get("category", "")), str(row.get("level", "")))].append(row)
    selected: list[dict] = []
    for key in sorted(groups):
        items = list(groups[key])
        rng.shuffle(items)
        k = max(1, round(len(items) * target / len(rows)))
        selected.extend(items[:k])
    rng.shuffle(selected)
    if len(selected) > target:
        selected = selected[:target]
    elif len(selected) < target:
        chosen_ids = {r["id"] for r in selected}
        rest = [r for r in rows if r["id"] not in chosen_ids]
        rng.shuffle(rest)
        selected.extend(rest[: target - len(selected)])
    return selected


def build_mixed_dataset(
    gsm8k_path: Path,
    math_path: Path,
    gsm8k_count: int = 3500,
    math_count: int = 3500,
    max_math_chars: int = 3200,
    seed: int = 42,
) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    gsm8k_rows = load_jsonl(gsm8k_path)
    math_rows = [
        r for r in load_jsonl(math_path)
        if "\\boxed{" in r["messages"][-1]["content"]
        and len(r["messages"][-1]["content"]) <= max_math_chars
    ]
    rng.shuffle(gsm8k_rows)
    gsm8k_sel = gsm8k_rows[:gsm8k_count]
    math_sel = stratified_sample(math_rows, math_count, rng)

    combined = gsm8k_sel + math_sel
    rng.shuffle(combined)

    ids = [r["id"] for r in combined]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids detected in mixed dataset")

    stats = {
        "total": len(combined),
        "gsm8k": len(gsm8k_sel),
        "math": len(math_sel),
        "math_pool_after_filter": len(math_rows),
        "sources": dict(Counter(r["source"] for r in combined)),
        "math_levels": dict(Counter(r.get("level") for r in math_sel)),
        "avg_gsm8k_chars": round(
            sum(len(r["messages"][-1]["content"]) for r in gsm8k_sel) / len(gsm8k_sel), 1
        ),
        "avg_math_chars": round(
            sum(len(r["messages"][-1]["content"]) for r in math_sel) / len(math_sel), 1
        ),
    }
    return combined, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="构造 GSM8K + MATH 混合分布 SFT 数据集")
    parser.add_argument("--gsm8k", type=Path, default=REPO_ROOT / "data/processed/sft/gsm8k-train.jsonl")
    parser.add_argument("--math", type=Path, default=REPO_ROOT / "data/processed/sft/math-train.jsonl")
    parser.add_argument("--gsm8k-count", type=int, default=3500)
    parser.add_argument("--math-count", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data/processed/sft/gsm8k-math-mix-train.jsonl",
    )
    args = parser.parse_args()

    combined, stats = build_mixed_dataset(
        args.gsm8k,
        args.math,
        gsm8k_count=args.gsm8k_count,
        math_count=args.math_count,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), **stats}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
