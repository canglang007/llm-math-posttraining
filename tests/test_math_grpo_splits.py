"""MATH Level 2–4 GRPO 切分脚本与防泄漏审计的 CPU 单测。"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_data_integrity import audit_math_integrity  # noqa: E402
from build_math_grpo_splits import build_math_grpo_splits  # noqa: E402

CATEGORIES = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]
LEVELS = ["Level 1", "Level 2", "Level 3", "Level 4", "Level 5"]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _make_synthetic_math_train(per_stratum: int = 10) -> list[dict]:
    rows = []
    idx = 0
    for cat in CATEGORIES:
        for lvl in LEVELS:
            for k in range(per_stratum):
                rows.append(
                    {
                        "id": f"math-{cat}-train-{idx}",
                        "question": f"Solve {cat} {lvl} #{k}",
                        "answer": str(k + 1),
                        "solution": f"Steps -> \\boxed{{{k + 1}}}",
                        "category": cat,
                        "level": lvl,
                    }
                )
                idx += 1
    # 混入一条空答案样本，验证过滤逻辑
    rows.append(
        {
            "id": "math-algebra-train-empty",
            "question": "Broken problem",
            "answer": "   ",
            "solution": "",
            "category": "algebra",
            "level": "Level 3",
        }
    )
    return rows


def test_build_math_grpo_splits_stratified_and_disjoint(tmp_path: Path) -> None:
    raw_rows = _make_synthetic_math_train(per_stratum=10)
    raw_path = tmp_path / "train.jsonl"
    _write_jsonl(raw_path, raw_rows)

    # 模拟 E1-Mix 已见过每层前 2 题
    mix_rows = []
    seen_per_key: Counter[tuple[str, str]] = Counter()
    for row in raw_rows:
        key = (row["category"], row["level"])
        if row["answer"].strip() and seen_per_key[key] < 2:
            mix_rows.append({"id": row["id"], "source": "math"})
            seen_per_key[key] += 1
    mix_path = tmp_path / "mix.jsonl"
    _write_jsonl(mix_path, mix_rows)

    train_a, dev_a, stats_a = build_math_grpo_splits(
        raw_path, train_size=84, dev_size=42, exclude_paths=[mix_path], seed=42
    )
    train_b, dev_b, _ = build_math_grpo_splits(
        raw_path, train_size=84, dev_size=42, exclude_paths=[mix_path], seed=42
    )

    assert len(train_a) == 84
    assert len(dev_a) == 42
    assert [r["id"] for r in train_a] == [r["id"] for r in train_b]
    assert [r["id"] for r in dev_a] == [r["id"] for r in dev_b]

    # 仅保留 Level 2–4 且覆盖全部 7×3=21 层
    assert stats_a["train"]["strata_covered"] == 21
    assert stats_a["dev"]["strata_covered"] == 21
    assert all(r["level"] in {"Level 2", "Level 3", "Level 4"} for r in train_a + dev_a)
    assert all(r["id"] != "math-algebra-train-empty" for r in train_a + dev_a)

    # 严格零交集
    train_ids = {r["id"] for r in train_a}
    dev_ids = {r["id"] for r in dev_a}
    mix_ids = {r["id"] for r in mix_rows}
    assert not (train_ids & dev_ids)
    assert not (train_ids & mix_ids)
    assert not (dev_ids & mix_ids)


def test_audit_math_integrity_detects_leakage(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "data/raw/math/train.jsonl",
        [
            {"id": "m-tr-1", "question": "q1", "answer": "1", "level": "Level 2"},
            {"id": "m-tr-2", "question": "q2", "answer": "2", "level": "Level 3"},
            {"id": "m-tr-3", "question": "q3", "answer": "3", "level": "Level 4"},
        ],
    )
    _write_jsonl(
        tmp_path / "data/raw/math/test.jsonl",
        [{"id": "m-te-1", "question": "qt", "answer": "9", "level": "Level 3"}],
    )
    _write_jsonl(
        tmp_path / "data/processed/math/test_stratified_500.jsonl",
        [{"id": "m-te-1", "question": "qt", "answer": "9", "level": "Level 3"}],
    )
    _write_jsonl(
        tmp_path / "data/processed/sft/gsm8k-math-mix-train.jsonl",
        [{"id": "m-tr-1", "source": "math"}, {"id": "g-tr-1", "source": "gsm8k"}],
    )
    _write_jsonl(
        tmp_path / "data/processed/math/grpo_l24_train.jsonl",
        [{"id": "m-tr-2", "question": "q2", "answer": "2", "level": "Level 3"}],
    )
    _write_jsonl(
        tmp_path / "data/processed/math/grpo_l24_dev.jsonl",
        [{"id": "m-tr-3", "question": "q3", "answer": "3", "level": "Level 4"}],
    )

    clean = audit_math_integrity(root=tmp_path)
    assert clean is not None
    assert clean["passed"] is True

    # 故意把 MATH-500 题放进 grpo_l24_dev，审计必须失败
    _write_jsonl(
        tmp_path / "data/processed/math/grpo_l24_dev.jsonl",
        [{"id": "m-te-1", "question": "qt", "answer": "9", "level": "Level 3"}],
    )
    leaked = audit_math_integrity(root=tmp_path)
    assert leaked is not None
    assert leaked["passed"] is False
    assert leaked["checks"]["grpo_dev_cap_math500"] == 1
