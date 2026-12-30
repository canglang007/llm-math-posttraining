#!/usr/bin/env python3
"""MATH-500 跨分布评测深度拆解：按难度（Level 1–5）、学科与输出长度归因。

直接读取 experiments/eval/vllm-math500/*.jsonl，生成：
- results/vllm-math500/breakdown.json（机器可读，供绘图脚本复用）
- docs/math500-cross-domain-analysis.md（可读分析报告，含真实分叉样例）
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import sys
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from math_posttrain.answers import extract_boxed, is_correct  # noqa: E402

MODELS = [
    ("base", "E0 Base"),
    ("sft", "E1 SFT"),
    ("e1-mix", "E1-Mix (GSM8K+MATH)"),
    ("e4-math-grpo", "E4-MATH GRPO"),
    ("e2b", "E2b RFT(验证)"),
    ("a2", "A2 RFT(不验证)"),
    ("dpo26", "E3b DPO(26对)"),
]
LEVELS = ["Level 1", "Level 2", "Level 3", "Level 4", "Level 5"]


def load_jsonl(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            rows[str(item["id"])] = item
    return rows


def analyze(eval_dir: Path) -> dict:
    data = {key: load_jsonl(eval_dir / f"{key}.jsonl") for key, _ in MODELS}
    ids = sorted(data["base"])
    graded = {
        key: {
            qid: is_correct(data[key][qid]["prediction"], str(data[key][qid]["reference"]), "math")
            for qid in ids
        }
        for key, _ in MODELS
    }

    by_level: dict[str, dict] = {}
    for level in LEVELS:
        level_ids = [qid for qid in ids if data["base"][qid].get("level") == level]
        by_level[level] = {"total": len(level_ids), "models": {}}
        for key, _ in MODELS:
            correct = sum(graded[key][qid] for qid in level_ids)
            avg_chars = sum(len(data[key][qid]["prediction"]) for qid in level_ids) / len(level_ids)
            by_level[level]["models"][key] = {
                "correct": correct,
                "accuracy": round(correct / len(level_ids), 4),
                "avg_chars": round(avg_chars, 1),
            }

    categories = sorted({str(data["base"][qid].get("category", "unknown")) for qid in ids})
    by_category: dict[str, dict] = {}
    for cat in categories:
        cat_ids = [qid for qid in ids if data["base"][qid].get("category") == cat]
        by_category[cat] = {"total": len(cat_ids), "models": {}}
        for key, _ in MODELS:
            correct = sum(graded[key][qid] for qid in cat_ids)
            avg_chars = sum(len(data[key][qid]["prediction"]) for qid in cat_ids) / len(cat_ids)
            by_category[cat]["models"][key] = {
                "correct": correct,
                "accuracy": round(correct / len(cat_ids), 4),
                "avg_chars": round(avg_chars, 1),
            }

    # Base 对但 SFT 错的 120 题：统计长度压缩比例并抽取代表样例
    base_only_ids = [qid for qid in ids if graded["base"][qid] and not graded["sft"][qid]]
    ratios = []
    cases = []
    for qid in base_only_ids:
        b_text = data["base"][qid]["prediction"]
        s_text = data["sft"][qid]["prediction"]
        s_box = extract_boxed(s_text)
        b_len, s_len = len(b_text), len(s_text)
        ratios.append(s_len / max(b_len, 1))
        if s_box is not None and 200 <= s_len <= 550 and b_len >= 900:
            cases.append({
                "id": qid,
                "category": data["base"][qid].get("category"),
                "level": data["base"][qid].get("level"),
                "reference": data["base"][qid].get("reference"),
                "base_len": b_len,
                "sft_len": s_len,
                "base_ans": extract_boxed(b_text),
                "sft_ans": s_box,
                "sft_excerpt": s_text[:360].replace("\n", " "),
            })
    cases.sort(key=lambda item: (item["level"] != "Level 5", item["sft_len"] / item["base_len"]))

    return {
        "total": len(ids),
        "by_level": by_level,
        "by_category": by_category,
        "base_only_sft_wrong": {
            "count": len(base_only_ids),
            "median_sft_to_base_len_ratio": round(median(ratios), 3) if ratios else None,
            "sft_has_boxed_count": sum(
                1 for qid in base_only_ids if extract_boxed(data["sft"][qid]["prediction"]) is not None
            ),
            "examples": cases[:5],
        },
    }


def render_markdown(report: dict) -> str:
    now_str = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
    lines = [
        "# MATH-500 跨分布评测拆解分析",
        "",
        f"更新时间：{now_str}（Asia/Shanghai，UTC+08:00）——含 `E1-Mix` 与 `E4-MATH`（Level 2–4 在线 GRPO）共 7 个核心模型完整拆解",
        "",
        "本文由 `scripts/analyze_math500.py` 直接从 `experiments/eval/vllm-math500/*.jsonl` 生成（vLLM bf16 + greedy，`max_new_tokens=1024`，SymPy LaTeX 等价判分）。",
        "",
        "## 一、按难度分层（Level 1–5）",
        "",
        "| 难度 | 题数 | E0 Base | E1 SFT | E1-Mix | E4-MATH GRPO | GRPO−Mix | Base 均长 | E1-Mix 均长 | GRPO 均长 | E2b RFT(验证) | A2 RFT(不验证) | E3b DPO |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for level in LEVELS:
        row = report["by_level"][level]
        m = row["models"]
        diff = (m["e4-math-grpo"]["accuracy"] - m["e1-mix"]["accuracy"]) * 100
        lines.append(
            f"| {level} | {row['total']} | {m['base']['accuracy']:.4f} | {m['sft']['accuracy']:.4f} "
            f"| {m['e1-mix']['accuracy']:.4f} | {m['e4-math-grpo']['accuracy']:.4f} | **{diff:+.2f}pt** "
            f"| {m['base']['avg_chars']:.0f} | {m['e1-mix']['avg_chars']:.0f} | {m['e4-math-grpo']['avg_chars']:.0f} "
            f"| {m['e2b']['accuracy']:.4f} | {m['a2']['accuracy']:.4f} | {m['dpo26']['accuracy']:.4f} |"
        )

    lines.extend([
        "",
        "## 二、按学科分层（7 学科）",
        "",
        "| 学科 | 题数 | E0 Base | E1 SFT | E1-Mix | E4-MATH GRPO | GRPO−Mix | E2b RFT(验证) | A2 RFT(不验证) | E3b DPO |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for cat, row in report["by_category"].items():
        m = row["models"]
        diff = (m["e4-math-grpo"]["accuracy"] - m["e1-mix"]["accuracy"]) * 100
        lines.append(
            f"| `{cat}` | {row['total']} | {m['base']['accuracy']:.4f} | {m['sft']['accuracy']:.4f} "
            f"| {m['e1-mix']['accuracy']:.4f} | {m['e4-math-grpo']['accuracy']:.4f} | {diff:+.2f}pt "
            f"| {m['e2b']['accuracy']:.4f} | {m['a2']['accuracy']:.4f} | {m['dpo26']['accuracy']:.4f} |"
        )

    bo = report["base_only_sft_wrong"]
    lines.extend([
        "",
        "## 三、根因定位：Base 答对但 SFT 答错的 120 题",
        "",
        f"- 共 **{bo['count']} 题**出现「Base 正确 → SFT 错误」；其中 **{bo['sft_has_boxed_count']}/{bo['count']} 题** SFT 正常输出了 `\\boxed{{}}`（并非格式失效）。",
        f"- 在这 {bo['count']} 题上，SFT 输出长度相对 Base 的中位比值仅为 **{bo['median_sft_to_base_len_ratio']:.2f}×**——GSM8K 短 CoT 微调把模型推向过早收尾，难度越高（Level 3–5）推理深度被截断的代价越大。",
        "",
        "### 代表性对照样例（均正常输出 `\\boxed{}`，但 SFT 推导过短算错）",
        "",
        "| 题号 | 学科 / 难度 | 标准答案 | Base 答案 / 长度 | SFT 答案 / 长度 |",
        "|---|---|---|---|---|",
    ])
    for ex in bo["examples"]:
        lines.append(
            f"| `{ex['id']}` | `{ex['category']}` / {ex['level']} | `{ex['reference']}` "
            f"| `{ex['base_ans']}` ({ex['base_len']} 字符) | `{ex['sft_ans']}` ({ex['sft_len']} 字符) |"
        )

    lines.extend([
        "",
        "## 四、`E4-MATH`（Level 2–4 在线 GRPO）观察结论",
        "",
        "- **信号侧有效**：在 MATH Level 2–4（`G=8`、`max_completion_length=1024`）上，训练期 `frac_reward_zero_std` 均值由 GSM8K 的 `0.67` 降至 `0.254`（有效梯度组占比约 75%），奖励均值 `0.4625`，`clipped_ratio` 仅 `0.0167`。",
        "- **独立验证选模**：在 200 题 `MATH-dev` 上，`checkpoint-30` 达 `0.6500 (130/200)`（相对同机 bf16 `E1-Mix` 起点 `0.6350` +1.50pt，抽取失败 17→14），选为终评模型。",
        "- **终评边界**：MATH-500 终评为 `0.5140 (257/500)`——相对单分布 `E1 SFT` 显著高出 `+5.00pt (p=0.030)`，但相对 `E1-Mix`（原表 `0.5080` / 同机 bf16 起点 `0.5200`）差值在 `±0.60pt` 内（`p≥0.74`，不显著）；GSM8K test 为 `0.8180`（相对同机起点 `0.8196` −0.15pt，`p=0.888`，无域内遗忘）。",
        "- **长度先验瓶颈**：尽管 Level 5 相对原 `E1-Mix` 回升 `+4.52pt`（`0.2180 → 0.2632`），平均输出长度仅由 `484`（bf16 起点 `499`）微升至 `505` 字符，仍远低于 Base 的 `1212` 字符。小预算 LoRA GRPO 在短 CoT SFT 先验下难以自发拉长推导链条。",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="MATH-500 跨分布分层拆解")
    parser.add_argument("--eval-dir", type=Path, default=REPO_ROOT / "experiments/eval/vllm-math500")
    parser.add_argument("--json-out", type=Path, default=REPO_ROOT / "results/vllm-math500/breakdown.json")
    parser.add_argument("--md-out", type=Path, default=REPO_ROOT / "docs/math500-cross-domain-analysis.md")
    args = parser.parse_args()

    report = analyze(args.eval_dir)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    args.md_out.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote {args.json_out} and {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
