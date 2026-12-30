"""E4 / 方案 A GRPO：用可验证奖励（公开答案对错）做在线 RL。

支持 GSM8K（`####`）与 MATH（`\\boxed{}` + SymPy LaTeX 等价）两套规则验证口径：
- 在线采样 G 条候选轨迹、用公开答案 `is_correct` 给 0/1 规则奖励，无需 Critic 网络；
- 起点固定为已建立规范收尾的 SFT adapter（`config.model.base_adapter`，如 E1 或 E1-Mix），
  避免从 Base 直接 RL 导致格式坍缩；
- 停止符对齐 SFT 训练目标 `TRAIN_STOP_TOKEN`（`<|endoftext|>`，id 151643），
  同时将 ChatML 特殊停止符并入生成配置，防止答完不停止；
- 训练日志落盘到 `<output_dir>/grpo_metrics.jsonl` 与 `grpo_metrics_summary.json`，
  完整记录 `frac_reward_zero_std`、`reward` 与生成长度统计。
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from math_posttrain.answers import is_correct  # noqa: E402
from math_posttrain.config import load_config  # noqa: E402
from math_posttrain.data import load_examples  # noqa: E402
from math_posttrain.prompts import (  # noqa: E402
    build_chat_messages,
    resolve_eos_token_ids,
    truncate_generation,
)
from math_posttrain.sft import TRAIN_STOP_TOKEN  # noqa: E402


def build_prompt_dataset(config: dict, dataset_name: str, limit: int | None) -> list[dict]:
    """构造 GRPO 训练集：只给 prompt + 参考答案，答案只用于算奖励，不进模型输入。"""
    path = config["training"]["prompt_file"]
    examples = load_examples(path, source=dataset_name, split="train")
    if limit and limit > 0:
        examples = examples[:limit]
    rows = []
    for example in examples:
        rows.append(
            {
                "prompt": build_chat_messages(example.question, dataset_name),
                "reference": example.answer,
            }
        )
    return rows


def build_dry_run_completions(reference: str, dataset_name: str) -> list[str]:
    """按数据集构造一正一负样例输出，用于 --dry-run 校验奖励函数链路。"""
    ref = str(reference).strip()
    wrong = "-999999" if ref != "-999999" else "-888888"
    if dataset_name == "gsm8k":
        return [f"steps\n#### {ref}", f"steps\n#### {wrong}"]
    if dataset_name == "math":
        return [
            f"steps\nTherefore, the final answer is \\boxed{{{ref}}}.",
            f"steps\nTherefore, the final answer is \\boxed{{{wrong}}}.",
        ]
    raise ValueError(f"unknown dataset: {dataset_name}")


def check_sympy_latex_available() -> bool:
    """检查 SymPy LaTeX 等价解析是否可用（需要 sympy + antlr4-python3-runtime）。"""
    try:
        from sympy import simplify
        from sympy.parsing.latex import parse_latex

        return bool(simplify(parse_latex(r"\frac{1}{2}") - parse_latex("0.5")) == 0)
    except Exception:
        return False


def make_reward_fn(dataset_name: str):
    """规则奖励：答案解析后与公开答案比较，对=1.0、错=0.0。

    GRPO 的 completion 可能是 str（plain prompt）或 [{"role","content"}]（conversational），
    两种都要能处理。奖励函数只读字符串，不碰模型内部状态。
    """

    def correctness_reward(completions, reference, **kwargs):
        rewards = []
        for completion, ref in zip(completions, reference):
            if isinstance(completion, str):
                text = completion
            else:
                text = completion[-1]["content"] if completion else ""
            text = truncate_generation(text)
            rewards.append(1.0 if is_correct(text, str(ref), dataset_name) else 0.0)
        return rewards

    return correctness_reward


def configure_grpo_eos(model: Any, tokenizer: Any) -> dict[str, Any]:
    """对齐 GRPO 在线采样与 E1 / E1-Mix SFT 的停止符配置。

    - E1 与 E1-Mix 在 SFT 阶段均将 assistant 收尾替换为 `<|endoftext|>`（151643），
      因此保持 `tokenizer.eos_token` 为 `<|endoftext|>`（标量 id 供 TRL 做 post-EOS mask）；
    - 同时通过 `resolve_eos_token_ids` 将 `<|im_end|>`、`<|im_start|>` 并入
      `model.generation_config.eos_token_id`，防止采样阶段续写跑飞。
    """
    unk = getattr(tokenizer, "unk_token_id", None)
    stop_id = tokenizer.convert_tokens_to_ids(TRAIN_STOP_TOKEN)
    if isinstance(stop_id, int) and stop_id != unk and getattr(tokenizer, "eos_token", None) != TRAIN_STOP_TOKEN:
        tokenizer.eos_token = TRAIN_STOP_TOKEN
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_eos = getattr(tokenizer, "eos_token_id", None)
    if base_eos is None and isinstance(stop_id, int) and stop_id != unk:
        base_eos = stop_id
    eos_ids = resolve_eos_token_ids(tokenizer, base_eos)

    gen_config = getattr(model, "generation_config", None)
    if gen_config is not None and eos_ids:
        gen_config.eos_token_id = eos_ids

    return {
        "stop_token": TRAIN_STOP_TOKEN,
        "tokenizer_eos_token_id": base_eos,
        "generation_eos_token_ids": eos_ids,
    }


def extract_grpo_log_record(logs: dict[str, Any], step: int) -> dict[str, Any] | None:
    """从 TRL GRPOTrainer 单步日志中提取核心可观测指标。"""
    if not isinstance(logs, dict):
        return None
    reward = logs.get("reward", logs.get("rewards/correctness_reward/mean"))
    reward_std = logs.get("reward_std", logs.get("rewards/correctness_reward/std"))
    zero_std = logs.get("frac_reward_zero_std")
    mean_len = logs.get("completions/mean_length")
    if all(value is None for value in (reward, zero_std, mean_len, logs.get("loss"))):
        return None
    return {
        "step": int(step),
        "epoch": logs.get("epoch"),
        "loss": logs.get("loss"),
        "grad_norm": logs.get("grad_norm"),
        "learning_rate": logs.get("learning_rate"),
        "kl": logs.get("kl"),
        "reward": reward,
        "reward_std": reward_std,
        "frac_reward_zero_std": zero_std,
        "completion_mean_length": mean_len,
        "completion_max_length": logs.get("completions/max_length"),
        "completion_clipped_ratio": logs.get("completions/clipped_ratio"),
        "completion_mean_terminated_length": logs.get("completions/mean_terminated_length"),
        "step_time": logs.get("step_time"),
    }


def summarize_grpo_log_history(log_history: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总 GRPO 训练全过程的奖励、零方差占比与生成长度统计。"""
    records = []
    for index, entry in enumerate(log_history):
        step = int(entry.get("step", index + 1))
        rec = extract_grpo_log_record(entry, step=step)
        if rec is not None:
            records.append(rec)

    def _vals(field: str) -> list[float]:
        return [float(r[field]) for r in records if r.get(field) is not None]

    rewards = _vals("reward")
    zero_stds = _vals("frac_reward_zero_std")
    lengths = _vals("completion_mean_length")
    clipped = _vals("completion_clipped_ratio")

    def _mean(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 4) if xs else None

    return {
        "logged_steps": len(records),
        "reward_mean": _mean(rewards),
        "reward_first": rewards[0] if rewards else None,
        "reward_last": rewards[-1] if rewards else None,
        "frac_reward_zero_std_mean": _mean(zero_stds),
        "frac_reward_zero_std_min": min(zero_stds) if zero_stds else None,
        "frac_reward_zero_std_max": max(zero_stds) if zero_stds else None,
        "completion_mean_length_avg": _mean(lengths),
        "completion_mean_length_max": max(lengths) if lengths else None,
        "completion_clipped_ratio_avg": _mean(clipped),
    }


def _make_metrics_callback(metrics_path: Path):
    """每步将 GRPO 关键日志追加写入 JSONL，便于中断恢复与实时监控。"""
    from transformers import TrainerCallback

    class GrpoMetricsLogger(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            record = extract_grpo_log_record(logs or {}, step=int(state.global_step))
            if record is not None:
                metrics_path.parent.mkdir(parents=True, exist_ok=True)
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    return GrpoMetricsLogger()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model-path", default=None, help="覆盖配置中的 model.path")
    parser.add_argument("--base-adapter", default=None, help="覆盖配置中的 model.base_adapter")
    parser.add_argument("--output-dir", default=None, help="覆盖配置中的 training.output_dir")
    parser.add_argument("--max-steps", type=int, default=None, help="覆盖配置中的 training.max_steps")
    parser.add_argument(
        "--allow-no-sympy",
        action="store_true",
        help="允许在缺少 SymPy LaTeX 解析依赖时继续运行 MATH GRPO（不推荐）",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.model_path:
        config["model"]["path"] = args.model_path
    if args.base_adapter:
        config["model"]["base_adapter"] = args.base_adapter
    training = config["training"]
    if args.output_dir:
        training["output_dir"] = args.output_dir
    if args.max_steps is not None:
        training["max_steps"] = args.max_steps

    dataset_name = str(training.get("dataset", "gsm8k"))
    limit = int(training.get("num_prompts", 120))

    rows = build_prompt_dataset(config, dataset_name, limit)
    if not rows:
        raise SystemExit("empty GRPO prompt set")

    adapter = config["model"].get("base_adapter")
    num_generations = int(training.get("num_generations", 4))
    bs = int(training.get("per_device_train_batch_size", 1))
    accum = int(training.get("gradient_accumulation_steps", 4))
    if (bs * accum) % num_generations != 0:
        raise SystemExit(
            f"per_device_train_batch_size * gradient_accumulation_steps ({bs * accum}) "
            f"must be divisible by num_generations ({num_generations})"
        )

    sympy_ok = check_sympy_latex_available() if dataset_name == "math" else None
    plan = {
        "model": config["model"]["path"],
        "base_adapter": adapter,
        "base_adapter_exists": bool(adapter and Path(adapter).exists()),
        "prompts": len(rows),
        "dataset": dataset_name,
        "num_generations": num_generations,
        "max_completion_length": int(training.get("max_completion_length", 384)),
        "per_device_train_batch_size": bs,
        "gradient_accumulation_steps": accum,
        "prompts_per_optimizer_step": (bs * accum) // num_generations,
        "max_steps": int(training["max_steps"]) if training.get("max_steps") else -1,
        "beta": float(training.get("beta", 0.0)),
        "learning_rate": float(training["learning_rate"]),
        "expected_stop_token": TRAIN_STOP_TOKEN,
        "sympy_latex_available": sympy_ok,
        "output_dir": training["output_dir"],
    }
    if args.dry_run:
        sample_completions = build_dry_run_completions(rows[0]["reference"], dataset_name)
        sample = make_reward_fn(dataset_name)(
            completions=sample_completions,
            reference=[rows[0]["reference"], rows[0]["reference"]],
        )
        plan["reward_sanity_check"] = sample
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        if sample != [1.0, 0.0]:
            raise SystemExit(f"reward sanity check failed: expected [1.0, 0.0], got {sample}")
        return

    if dataset_name == "math" and not sympy_ok and not args.allow_no_sympy:
        raise SystemExit(
            "SymPy LaTeX parser is unavailable (install sympy and antlr4-python3-runtime via `pip install -e '.[eval]'`), "
            "or pass --allow-no-sympy to run with string/numeric equivalence only."
        )
    if not adapter:
        raise SystemExit("config.model.base_adapter is required: GRPO must start from the SFT adapter")
    if not Path(adapter).exists():
        raise SystemExit(f"base adapter not found: {adapter}")

    from datasets import Dataset as HFDataset
    from trl import GRPOConfig, GRPOTrainer

    from math_posttrain.training import load_model_and_tokenizer

    model, tokenizer = load_model_and_tokenizer(config)
    eos_info = configure_grpo_eos(model, tokenizer)
    plan["eos_config"] = eos_info

    # TRL 0.29 要求 datasets.Dataset；额外列（reference）会自动传给 reward_funcs。
    train_dataset = HFDataset.from_list(rows)

    grpo_kwargs: dict[str, Any] = {
        "output_dir": training["output_dir"],
        "num_generations": num_generations,
        "max_completion_length": int(training.get("max_completion_length", 384)),
        "temperature": float(training.get("temperature", 0.9)),
        # beta=0：不启用 KL/ref model，省下显存并规避单 adapter 下 disable_adapter() 退回 Base；
        # 若需启用 beta=0.04 的 KL 约束，建议先将起始 adapter 合并进底座再挂新 LoRA。
        "beta": float(training.get("beta", 0.0)),
        "per_device_train_batch_size": bs,
        "gradient_accumulation_steps": accum,
        "learning_rate": float(training["learning_rate"]),
        "num_train_epochs": float(training.get("num_train_epochs", 1)),
        "max_steps": int(training["max_steps"]) if training.get("max_steps") else -1,
        "warmup_ratio": float(training.get("warmup_ratio", 0.05)),
        "lr_scheduler_type": training.get("lr_scheduler_type", "cosine"),
        "logging_steps": int(training.get("logging_steps", 2)),
        "save_strategy": training.get("save_strategy", "steps"),
        "save_steps": int(training.get("save_steps", 20)),
        "save_total_limit": int(training.get("save_total_limit", 2)),
        "bf16": bool(training.get("bf16", True)),
        "gradient_checkpointing": bool(training.get("gradient_checkpointing", True)),
        "gradient_checkpointing_kwargs": (
            {"use_reentrant": False} if bool(training.get("gradient_checkpointing", True)) else None
        ),
        "optim": training.get("optim", "paged_adamw_8bit"),
        "seed": int(training["seed"]),
        "scale_rewards": training.get("scale_rewards", "group"),
        "report_to": [],
    }
    if "generation_kwargs" in inspect.signature(GRPOConfig.__init__).parameters and eos_info["generation_eos_token_ids"]:
        grpo_kwargs["generation_kwargs"] = {"eos_token_id": eos_info["generation_eos_token_ids"]}

    grpo_args = GRPOConfig(**grpo_kwargs)
    output_dir = Path(training["output_dir"])
    metrics_jsonl = output_dir / "grpo_metrics.jsonl"
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[make_reward_fn(dataset_name)],
        args=grpo_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        callbacks=[_make_metrics_callback(metrics_jsonl)],
    )
    trainer.train()
    trainer.save_model(training["output_dir"])
    tokenizer.save_pretrained(training["output_dir"])

    metrics_summary = summarize_grpo_log_history(trainer.state.log_history)
    summary_path = output_dir / "grpo_metrics_summary.json"
    summary_path.write_text(json.dumps(metrics_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "saved": training["output_dir"],
                "metrics_log": str(metrics_jsonl),
                "metrics_summary_path": str(summary_path),
                "metrics_summary": metrics_summary,
                **plan,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
