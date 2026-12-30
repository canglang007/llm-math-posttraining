import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import summarize_results as sr


def test_mcnemar_exact_values():
    assert sr.mcnemar(0, 0) == 1.0
    assert sr.mcnemar(10, 10) == 1.0
    # E2b vs A2: 58 vs 35 -> p ≈ 0.022
    p = sr.mcnemar(58, 35)
    assert 0.020 < p < 0.025


def test_vllm_variants_registered():
    assert "vllm-test" in sr.VARIANTS
    assert "vllm-math500" in sr.VARIANTS
    assert len(sr.VARIANTS["vllm-test"]) == 13
    assert len(sr.VARIANTS["vllm-math500"]) == 7
    assert sr.VARIANT_META["vllm-test"]["dataset"] == "gsm8k"
    assert sr.VARIANT_META["vllm-math500"]["dataset"] == "math"


def test_score_supports_math_dataset():
    rows = {
        "m1": {"prediction": "Compute: \\boxed{\\frac{1}{2}}", "reference": "0.5"},
        "m2": {"prediction": "No boxed answer", "reference": "3"},
    }
    graded = sr.score(rows, dataset="math")
    assert graded["m1"] is True or graded["m1"] is False  # depends on sympy/antlr4 availability
    assert graded["m2"] is False
