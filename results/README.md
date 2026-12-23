# results/ —— 主表的机器可读版本

由 `scripts/summarize_results.py` 从原始评测 jsonl 重算生成，**不要手改**。
数字变了就重跑脚本，让代码成为唯一出处。

```bash
# 重算权威 vLLM bf16 结果（GSM8K test 1319 题 + MATH-500 跨分布）
python scripts/summarize_results.py --variant all-vllm --output-dir results

# 重算历史 HF 4bit dev-200 结果与数据纪律审计
python scripts/summarize_results.py --variant dev200 --output-dir results
python scripts/audit_data_integrity.py --json results/data-audit.json
```

| 目录 / 文件 | 内容 |
|---|---|
| `vllm-test/` | **权威终评**：GSM8K test 1319 题（11 个模型，vLLM 0.34 + bf16 + greedy）的 `summary.json / summary.csv / pairwise.csv` |
| `vllm-math500/` | **跨分布评测**：MATH-500（5 个核心模型，SymPy LaTeX 等价判分）的 `summary.json / summary.csv / pairwise.csv` |
| `summary.json` / `summary.csv` / `pairwise.csv` | 历史 HF 4bit dev-200 基准表（仅作历史对照，不与 vLLM 混用） |
| `data-audit.json` | 数据纪律审计：dev 泄漏、id 唯一性、训练数据来源、评测集合一致性 |

口径：GSM8K **dev-200**（从 train 划出的 500 题中的前 200 题），greedy 解码，batch_size=1，
HF 4bit（生成于 2026-11-17）。判分统一走 `math_posttrain.answers.is_correct`。

> 本目录**不含 test 结果**。test 1319 题的权威数字见 `docs/main-results.md` 第一节，
> 逐题预测在 `experiments/eval/vllm-test/`；两套口径不可混用。

完整表格、结论与解读见 `docs/main-results.md`；
资产位置、复现命令与已知缺口见 `docs/experiment-artifacts.md`。
