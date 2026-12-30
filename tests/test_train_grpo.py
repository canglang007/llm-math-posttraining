"""GRPO 训练脚本对 MATH 数据集的 CPU 可跑单测。

覆盖：
1. dry-run 样例构造与规则奖励校验（GSM8K #### vs MATH \\boxed{} + SymPy 等价）；
2. conversational 与 str 两种 completion 格式；
3. EOS 停止符与 E1-Mix 训练目标（<|endoftext|>）对齐；
4. GRPO 日志指标提取与汇总（frac_reward_zero_std / reward / completion 长度）；
5. 方案 A YAML 配置加载合法性。
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from math_posttrain.config import load_config  # noqa: E402
from math_posttrain.sft import TRAIN_STOP_TOKEN  # noqa: E402
from train_grpo import (  # noqa: E402
    build_dry_run_completions,
    check_sympy_latex_available,
    configure_grpo_eos,
    extract_grpo_log_record,
    make_reward_fn,
    summarize_grpo_log_history,
)


class _FakeTokenizer:
    def __init__(self, eos_token: str = "<|im_end|>") -> None:
        self._vocab = {
            "<|endoftext|>": 151643,
            "<|im_start|>": 151644,
            "<|im_end|>": 151645,
        }
        self.unk_token_id = None
        self.eos_token = eos_token
        self.pad_token = None

    @property
    def eos_token_id(self) -> int:
        return self._vocab[self.eos_token]

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._vocab.get(token)


def test_dry_run_completions_and_reward_for_math_and_gsm8k() -> None:
    math_fn = make_reward_fn("math")
    math_samples = build_dry_run_completions(r"\frac{3}{4}", "math")
    assert r"\boxed{\frac{3}{4}}" in math_samples[0]
    assert math_fn(math_samples, [r"\frac{3}{4}", r"\frac{3}{4}"]) == [1.0, 0.0]

    # conversational 格式 + SymPy 等价（0.75 == \frac{3}{4}）
    if check_sympy_latex_available():
        conv = [
            [{"role": "assistant", "content": r"Compute carefully: \boxed{0.75}"}],
            [{"role": "assistant", "content": r"Wrong answer \boxed{0.5}"}],
        ]
        assert math_fn(conv, [r"\frac{3}{4}", r"\frac{3}{4}"]) == [1.0, 0.0]

    gsm_fn = make_reward_fn("gsm8k")
    gsm_samples = build_dry_run_completions("42", "gsm8k")
    assert "#### 42" in gsm_samples[0]
    assert gsm_fn(gsm_samples, ["42", "42"]) == [1.0, 0.0]


def test_configure_grpo_eos_aligns_with_e1_mix_stop_token() -> None:
    tokenizer = _FakeTokenizer(eos_token="<|im_end|>")
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=151645))

    info = configure_grpo_eos(model, tokenizer)

    assert tokenizer.eos_token == TRAIN_STOP_TOKEN
    assert tokenizer.pad_token == TRAIN_STOP_TOKEN
    assert info["tokenizer_eos_token_id"] == 151643
    assert info["generation_eos_token_ids"] == [151643, 151645, 151644]
    assert model.generation_config.eos_token_id == [151643, 151645, 151644]


def test_extract_and_summarize_grpo_log_history() -> None:
    log_history = [
        {
            "step": 2,
            "epoch": 0.02,
            "loss": -0.01,
            "reward": 0.5,
            "reward_std": 0.25,
            "frac_reward_zero_std": 0.5,
            "completions/mean_length": 210.0,
            "completions/max_length": 340.0,
            "completions/clipped_ratio": 0.0,
        },
        {
            "step": 4,
            "epoch": 0.04,
            "loss": 0.02,
            "reward": 0.75,
            "reward_std": 0.2887,
            "frac_reward_zero_std": 0.25,
            "completions/mean_length": 260.0,
            "completions/max_length": 410.0,
            "completions/clipped_ratio": 0.125,
        },
        {"train_runtime": 120.0},  # 非单步训练指标，应被跳过
    ]

    rec = extract_grpo_log_record(log_history[0], step=2)
    assert rec is not None
    assert rec["frac_reward_zero_std"] == 0.5
    assert rec["completion_mean_length"] == 210.0

    summary = summarize_grpo_log_history(log_history)
    assert summary["logged_steps"] == 2
    assert summary["reward_first"] == 0.5
    assert summary["reward_last"] == 0.75
    assert summary["frac_reward_zero_std_mean"] == 0.375
    assert summary["completion_mean_length_avg"] == 235.0
    assert summary["completion_clipped_ratio_avg"] == 0.0625


def test_math_l24_grpo_config_valid() -> None:
    for rel in (
        "configs/grpo_qwen3_4b_math_l24_16gb.yaml",
        "configs/grpo_qwen3_4b_math_l24_24gb.yaml",
    ):
        cfg = load_config(REPO_ROOT / rel)
        training = cfg["training"]
        assert training["dataset"] == "math"
        assert training["max_completion_length"] in (768, 1024)
        assert (training["per_device_train_batch_size"] * training["gradient_accumulation_steps"]) % training[
            "num_generations"
        ] == 0
        assert training["beta"] == 0.0

    sft_24 = load_config(REPO_ROOT / "configs/sft_qwen3_4b_24gb_mix.yaml")
    assert sft_24["model"]["load_in_4bit"] is False
    assert (
        sft_24["training"]["per_device_train_batch_size"]
        * sft_24["training"]["gradient_accumulation_steps"]
        == 16
    )
