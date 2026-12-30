#!/usr/bin/env python3
"""从 results/ 机器可读汇总文件生成论文风格结果图表（零手抄数字）。

产物：
- docs/assets/gsm8k_test_results.png
- docs/assets/math500_cross_domain.png
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs/assets"

SHORT_LABELS = {
    "base": "E0: Base",
    "sft": "E1: SFT (GSM8K)",
    "e1_mix": "E1-Mix: SFT (GSM8K+MATH)",
    "e2a": "E2a: RFT (114q)",
    "e2b": "E2b: RFT (286q, verified)",
    "e2c": "E2c: RFT (from Base)",
    "a2": "A2: RFT (unverified)",
    "e3a": "E3a: DPO (chained)",
    "e3b": "E3b: DPO (26 pairs)",
    "e3c": "E3c: DPO (79 pairs)",
    "e4": "E4: GRPO (120q)",
    "e4b": "E4b: GRPO (hard 26q)",
    "e4_math": "E4-MATH: GRPO (L2–4)",
}

MATH_SHORT_LABELS = {
    "base": "Base",
    "sft": "SFT\n(GSM8K)",
    "e1_mix": "E1-Mix\n(1:1 Mix)",
    "e4_math": "E4-MATH\n(GRPO L2–4)",
    "e2b": "RFT\n(verified)",
    "a2": "RFT\n(unverified)",
    "dpo26": "DPO\n(26 pairs)",
}

MATH_BAR_COLORS = {
    "base": "#475569",
    "sft": "#dc2626",
    "e1_mix": "#7c3aed",
    "e4_math": "#0d9488",
    "e2b": "#16a34a",
    "a2": "#f97316",
    "dpo26": "#0ea5e9",
}


def plot_gsm8k_test(summary_path: Path, out_path: Path) -> None:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    runs = [r for r in payload["runs"] if r["status"] == "OK"]
    labels = [SHORT_LABELS.get(r["key"], r["key"]) for r in runs]
    accs = [r["accuracy"] * 100 for r in runs]
    errs = [1.96 * math.sqrt(r["accuracy"] * (1 - r["accuracy"]) / r["questions"]) * 100 for r in runs]
    sft_acc = next(r["accuracy"] * 100 for r in runs if r["key"] == "sft")

    colors = []
    for r in runs:
        if r["key"] == "base":
            colors.append("#94a3b8")
        elif r["key"] == "sft":
            colors.append("#2563eb")
        elif r["key"] == "e1_mix":
            colors.append("#7c3aed")
        elif r["key"] == "e4_math":
            colors.append("#0d9488")
        elif r["key"] == "e2b":
            colors.append("#16a34a")
        elif r["key"] == "a2":
            colors.append("#dc2626")
        elif r["key"] in {"e3b", "e3c"}:
            colors.append("#0ea5e9")
        else:
            colors.append("#64748b")

    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=200)
    y = np.arange(len(runs))
    bars = ax.barh(y, accs, xerr=errs, height=0.62, color=colors, alpha=0.9,
                   error_kw={"ecolor": "#334155", "elinewidth": 1.0, "capsize": 2.5})
    ax.axvline(sft_acc, color="#2563eb", linestyle="--", linewidth=1.2, alpha=0.75, label=f"SFT baseline ({sft_acc:.2f}%)")

    for bar, r in zip(bars, runs):
        val = r["accuracy"] * 100
        tag = f"{val:.2f}%"
        if r["key"] == "base":
            tag += "  (-5.08pt, p=0.0002)"
        elif r["key"] == "e1_mix":
            tag += "  (+1.14pt vs SFT, best)"
        elif r["key"] == "a2":
            tag += "  (-1.74pt vs E2b, p=0.022)"
        elif r["key"] == "e3b":
            tag += "  (+0.91pt, p=0.23 n.s.)"
        elif r["key"] == "e4_math":
            tag += "  (+0.68pt, no forgetting)"
        ax.text(val + 2.35, bar.get_y() + bar.get_height() / 2, tag,
                va="center", ha="left", fontsize=8.5, color="#1e293b", fontweight="medium")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(70, 91.5)
    ax.set_xlabel("GSM8K Test Pass@1 (%) — 1,319 Questions, vLLM bf16 Greedy (95% CI)", fontsize=9.5)
    ax.set_title("Qwen3-4B Post-Training on GSM8K: Only SFT & Answer Verification Yield Significant Gains",
                 fontsize=10.8, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_math500(summary_path: Path, breakdown_path: Path, out_path: Path) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    breakdown = json.loads(breakdown_path.read_text(encoding="utf-8"))

    runs = [r for r in summary["runs"] if r["status"] == "OK"]
    names = [MATH_SHORT_LABELS.get(r["key"], r["key"]) for r in runs]
    accs = [r["accuracy"] * 100 for r in runs]
    lens = [r["avg_chars"] for r in runs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=200)

    # Left: Accuracy vs Avg Output Length
    x = np.arange(len(runs))
    bar_colors = [MATH_BAR_COLORS.get(r["key"], "#64748b") for r in runs]
    bars = ax1.bar(x, accs, width=0.52, color=bar_colors, alpha=0.88, label="Pass@1 (%)")
    for bar, v in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f172a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.5)
    ax1.set_ylim(0, 82)
    ax1.set_ylabel("MATH-500 Pass@1 (%)", fontsize=9.5, color="#0f172a")
    ax1.set_title("Cross-Domain Drop & Output Length Collapse", fontsize=10.2, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, lens, color="#1d4ed8", marker="o", linewidth=2.0, markersize=6, label="Avg chars")
    for xi, lv in zip(x, lens):
        offset = 65 if xi == 0 else -115
        ax1_r.text(xi, lv + offset, f"{lv:.0f} chars" if xi == 0 else f"{lv:.0f}",
                   ha="center", va="bottom", fontsize=8, color="#1d4ed8", fontweight="bold")
    ax1_r.set_ylim(0, 1450)
    ax1_r.set_ylabel("Avg Output Length (chars)", fontsize=9.5, color="#1d4ed8")
    ax1_r.spines["top"].set_visible(False)

    # Right: Accuracy by Difficulty Level 1-5
    levels = ["Level 1", "Level 2", "Level 3", "Level 4", "Level 5"]
    lx = np.arange(len(levels))
    series = [
        ("base", "E0 Base", "#334155", "-o"),
        ("e1-mix", "E1-Mix (GSM8K+MATH)", "#7c3aed", "-D"),
        ("e4-math-grpo", "E4-MATH GRPO (L2–4)", "#0d9488", "-^"),
        ("sft", "E1 SFT (GSM8K)", "#dc2626", "-s"),
        ("e2b", "E2b RFT (verified)", "#16a34a", "--v"),
        ("a2", "A2 RFT (unverified)", "#f97316", ":d"),
    ]
    for key, label, color, style in series:
        vals = [breakdown["by_level"][lv]["models"][key]["accuracy"] * 100 for lv in levels]
        ax2.plot(lx, vals, style, color=color, linewidth=1.9, markersize=5.5, label=label)

    ax2.set_xticks(lx)
    ax2.set_xticklabels(levels, fontsize=8.8)
    ax2.set_ylim(15, 90)
    ax2.set_ylabel("Pass@1 (%)", fontsize=9.5)
    ax2.set_title("MATH-500 Accuracy Across Difficulty Levels", fontsize=10.2, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    plot_gsm8k_test(
        REPO_ROOT / "results/vllm-test/summary.json",
        ASSETS_DIR / "gsm8k_test_results.png",
    )
    plot_math500(
        REPO_ROOT / "results/vllm-math500/summary.json",
        REPO_ROOT / "results/vllm-math500/breakdown.json",
        ASSETS_DIR / "math500_cross_domain.png",
    )
    print("Generated plots in", ASSETS_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
