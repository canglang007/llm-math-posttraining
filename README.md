# LLM Math Post-Training：一个可量化的后训练数据引擎

[![CI](https://github.com/canglang007/llm-math-posttraining/actions/workflows/ci.yml/badge.svg)](https://github.com/canglang007/llm-math-posttraining/actions/workflows/ci.yml)

用一个 4B 模型（Qwen3-4B-Base）和公开数据（GSM8K / MATH），把**"后训练的数据怎么造、怎么验、值多少钱"**
做成可复现、可检验的实验：13 个模型权重（Base / 2 个 SFT / 4 个 RFT / 3 个 DPO / 3 个 GRPO）、
1319 题 GSM8K test 终评与 MATH-500 跨分布评测、每一步都做配对显著性检验，
**相对 E1 SFT 的 9 个 GSM8K 后训练变体及 MATH Level 2–4 在线 GRPO 相对起点的变化均未达统计显著**，这一结论一并记录。

> 一句话主张：**数据引擎的价值有两层——SFT 用官方 CoT 建立格式地基，自采样数据必须过答案验证才能用。**
> 其余所有方法（RFT / DPO / GRPO）在这个规模上都无法稳定超过 SFT。

## 摘要

| 结论 | 数字 | 显著性 |
|---|---|---|
| SFT 是唯一的大效应 | Base 0.7604 → SFT 0.8112，**+5.08pt** | p=0.0002 |
| 采样数据不经验证会伤模型 | 验证版 0.8120 vs 不验证版 0.7945，**+1.74pt** | p=0.022 |
| 其余方法均无显著增益 | 最好的 DPO(26 对) +0.91pt，其余 −1.0~+0.76pt | p≥0.23 |
| 单分布 SFT 存在跨分布对齐税 | MATH-500：Base 0.6260 → SFT 0.4640（**−16.20pt**），均长 1212→518 字符 | p=8.7e-11 |
| 混合分布 SFT（1:1）显著缓解退化 | 同 400 步：GSM8K 升至 **0.8226**（全场最高），MATH-500 回升至 **0.5080（+4.40pt）** | p=0.043 |
| 难分布在线 GRPO 缓解信号稀疏但未破长度先验 | `E1-Mix → MATH L2–4 GRPO`（G=8）：`zero_std` 0.67→0.254，MATH-500 **0.5140**（vs SFT +5.00pt，p=0.030；vs E1-Mix +0.60pt n.s.），GSM8K 0.8180 无遗忘 | p=0.820 (vs Mix) |

评测与线上服务统一使用 vLLM（0.34 + bf16 + greedy）。为与历史结果对照，评测前先做口径校准：
vLLM bf16 与历史 HF 4bit 的逐题一致率 84.5%，同精度下为 96.7%——差异主要来自 4bit 量化噪声，
因此两种口径的数字不可混用。

```mermaid
flowchart LR
    E0["E0: Qwen3-4B-Base\n0.7604 (抽取失败 13.3%)"] -->|"官方 CoT 6973 条\nLoRA SFT (+5.08pt, p=0.0002)"| E1["E1: SFT (ckpt-400)\n0.8112 (公共起点)"]
    E0 -->|"GSM8K+MATH 1:1\n7000 条 LoRA SFT"| E1m["E1-Mix: 混合 SFT\n0.8226 (MATH-500 0.5080)"]
    E1m -->|"MATH L2–4 在线 GRPO\nG=8, zero_std=0.254"| E4m["E4-MATH: GRPO\nGSM8K 0.8180 / MATH-500 0.5140"]
    E1 -->|"同题自采样 + 答案验证\n286 题"| E2b["E2b: RFT 验证版\n0.8120"]
    E1 -->|"同批候选不过滤\n含 12.9% 错解"| A2["A2: RFT 不验证\n0.7945 (-1.74pt vs E2b, p=0.022)"]
    E1 -->|"验证器偏好对\n26 / 79 对"| E3["E3b/c: DPO\n0.8203 / 0.8188 (p≥0.23)"]
    E1 -->|"在线采样 + 规则奖励\n120 / 26 题"| E4["E4/4b: GRPO\n0.8089 / 0.8112 (p≥0.76)"]
    E1m & E4m & E2b & A2 & E3 & E4 --> Eval["GSM8K test 1319 + MATH-500\nvLLM bf16 + McNemar 检验"]
```

## 主结果：test 1319 题（vLLM 0.34 + bf16 + greedy）

test 集全程未参与训练、过滤、选模或调参，仅用于最终评测一次。

| 阶段 | 模型 / 起点 | test 准确率 | 抽取失败 | 相对 SFT | McNemar p |
|---|---|---|---|---|---|
| E0 | Qwen3-4B-Base | 0.7604 (1003) | 175 (13.3%) | −5.08pt | **0.0002** |
| E1 | **SFT**（Base + LoRA，400 步） | 0.8112 (1070) | 3 (0.2%) | 基准 | — |
| E1-Mix | **SFT（GSM8K+MATH 1:1，400 步）** | **0.8226 (1085)** | 3 (0.2%) | **+1.14pt** | 0.238 |
| E2a | RFT（起点 SFT，114 题） | 0.8089 (1067) | 1 | −0.23pt | 0.848 |
| E2b | RFT（起点 SFT，286 题，**答案验证**） | 0.8120 (1071) | 0 | +0.08pt | 1.000 |
| E2c | RFT（起点 Base，287 题） | 0.8074 (1065) | 53 (4.0%) | −0.38pt | 0.807 |
| A2 | RFT（起点 SFT，286 题，**不验证**） | **0.7945 (1048)** | 0 | **−1.67pt** | 0.076 |
| E3a | DPO（起点 RFT，链式） | 0.8014 (1057) | 1 | −0.99pt | 0.319 |
| E3b | **DPO（起点 SFT，26 对）** | **0.8203 (1082)** | 2 | +0.91pt | 0.230 |
| E3c | DPO（起点 SFT，79 对） | 0.8188 (1080) | 3 | +0.76pt | 0.363 |
| E4 | GRPO（全量 120 题） | 0.8089 (1067) | 2 | −0.23pt | 0.766 |
| E4b | GRPO（仅 26 道难题） | 0.8112 (1070) | 1 | 0.00pt | 1.000 |
| E4-MATH | GRPO（起点 `E1-Mix`，MATH L2–4，G=8） | 0.8180 (1079) | 1 | +0.68pt | 0.554 |

所有后训练分支（RFT / DPO / GRPO）**从同一个 SFT checkpoint-400 出发**，超参一致，
差异才能归因到方法与数据，而不是起点。完整配对四格见 `docs/main-results.md` 第一节，机器可读汇总在 `results/vllm-test/`。

![GSM8K Test Results](docs/assets/gsm8k_test_results.png)

### 跨分布评测：MATH-500（vLLM 0.34 + bf16 + greedy，`max_new_tokens=1024`）

为验证单分布 GSM8K 后训练是否导致跨分布泛化退化，以及混合分布 SFT 与难分布在线 GRPO 的修复效果，在按 7 学科 × 5 难度分层抽样的 MATH-500 上评测 7 个核心模型（完整拆解见 `docs/math500-cross-domain-analysis.md`，机器可读汇总在 `results/vllm-math500/`）：

![MATH-500 Cross-Domain Analysis](docs/assets/math500_cross_domain.png)

## 三条发现及其证据链

### 1. SFT 的价值是「格式地基」，不是「算术能力」

Base 在**能输出可解析答案**的题上正确率 0.8767，反而比 SFT 的 0.8131 高；
但 Base 有 13.3% 的题压根没输出 `####` 结尾。SFT 把可解析率从 86.7% 拉到 99.8%，
test 准确率随之 +5.08pt（p=0.0002）。
→ 后面所有方法的提升，都建立在"先会规范收尾"这个地基上。

### 2. 自采样数据必须过答案验证，否则模型会学错

A2 消融与 E2b **只有一处差别**：同一批候选、同题量（286 题）、同起点、同超参，
A2 直接把候选全用上（其中 37 条、12.9% 是错误解）。结果：

| | E2b（验证） | A2（不验证） | 差值 |
|---|---|---|---|
| test | 0.8120 | 0.7945 | **+1.74pt（p=0.022）** |
| dev-200 | 0.870 | 0.875 | −0.5pt（p=1.000，判不出） |

失败样本证明机制：A2 的典型错误与训练里那些错误解**形态同源**——推理结构正确、局部算术滑落
（`900-2*60` 算成 840；总时长漏掉 10 分钟）。模型不会"自己纠正"数据里的错，而是把它当正确模式学进去。
样例见 `docs/failure-analysis-test.md`。

### 3. RFT / DPO / GRPO 相对 SFT 全部不显著——这是结论，不是失败

9 个对比里最好的 DPO(26 对) 也只有 +0.91pt（p=0.230）。原因可定位：

- **信息来源决定天花板**：RFT 的监督信号来自模型自己（自我蒸馏），上限即教师；
  DPO 的偏好标签来自公开答案验证（外部信号），两个数据量下都略高于 SFT。
- **分布决定有没有梯度，长度先验决定能不能拉长推理**：GSM8K 的 120 道题里 73% 模型 4 条候选全对，GRPO 的组内优势恒为 0（`frac_reward_zero_std≈0.67`）；只留 26 道难题后信号变强（`zero_std=0.33`），但 26 题只够过拟合。进一步以 `E1-Mix` 为起点、换到有区分度的 MATH Level 2–4（`G=8`、`max_completion_length=1024`，120 步 / 1920 条在线采样），`frac_reward_zero_std` 确实降至 **0.254**（步骤 61–90 低至 0.167），独立 `MATH-dev`（200 题）选出 `checkpoint-30`（0.6500 vs 起点 0.6350）；终评 MATH-500 为 **0.5140**（相对单分布 SFT +5.00pt，p=0.030；相对 `E1-Mix` +0.60pt / 同机 bf16 起点 −0.60pt，p≥0.74 不显著），GSM8K 为 **0.8180**（相对起点 −0.15pt，p=0.888，无域内遗忘）。均长仅从 484（bf16 起点 499）升至 505 字符，说明在短 CoT SFT 先验下，小预算 LoRA GRPO 无法自发恢复 Base 的 1212 字符长推理。
- **链式不如平行**：SFT→DPO 0.8203，SFT→RFT→DPO 0.8014。上游退化会被下游继承。

## 工程与实验方法

| 工程实践 | 具体做法 | 产物 |
|---|---|---|
| **消融设计** | A2 对照组与处理组只差一个变量（是否答案验证），其余全部对齐 | `configs/rft_qwen3_4b_12gb_a2nf.yaml` |
| **口径校准** | 用 vLLM 评测前先与历史 HF 结果逐题对照：同精度 96.7%、跨精度 84.5%，据此判定量化噪声为主因并统一 bf16 口径 | `scripts/compare_inference_backends.py` |
| **双后端评测** | HF（4bit，历史口径）与 vLLM（bf16，现行口径）并存，prompt/停止词/截断完全共用 | `scripts/evaluate_model.py --backend` |
| **统计检验** | 每个对比做 McNemar 配对检验，报 p 值而不是只报均值差 | `docs/main-results.md` |
| **失败分解** | 把"分数"拆成抽取失败率 × 可解析题正确率，区分"不会答"与"不会收尾" | `docs/failure-analysis-test.md` |
| **数据纪律** | test 只评一次；train/dev/test 严格隔离；自采样数据一律由公开答案验证 | `scripts/audit_data_integrity.py` |
| **可复现** | 124 个单测 + GitHub Actions CI；配置化训练；所有表格与图表由脚本从预测 jsonl 重算 | `pytest -q` |

## 局限与结论边界

- **规模小**：单底座（Qwen3-4B-Base），离线偏好分支（RFT/DPO）仅在 GSM8K 开展，混合分布 SFT（`E1-Mix`）与难分布在线 GRPO（`E4-MATH`，120 步 / 240 题 / 1920 条轨迹）覆盖 MATH Level 2–4 及 MATH-500 评测。所有"不显著"的结论只对当前模型规模与训练预算成立，不能外推成"DPO/GRPO 无效"。
- **dev-200 判不出 1pt 级效应**：A2 在 dev 上 p=1.000、在 test 上 p=0.022，是这件事最好的例证。
- **两套口径不可混用**：历史表为 HF 4bit（`docs/main-results.md` 第三节），
  权威表为 vLLM bf16（第一节），混用会引入约 15% 的逐题翻转。
- **未做**：多 seed 重复、更大模型（7B+）、Long-CoT 冷启动 SFT，以及千步量级以上的大预算 RL 训练。

## 仓库结构

```
configs/         训练配置（SFT / RFT / DPO / GRPO / A2 对照组，24GB 与 12GB 两套）
scripts/         数据构造、训练、采样、评测、校准、审计、失败分析
src/             数据/答案判定/prompt/训练/评测的库代码
tests/           124 个单测（数据纪律、答案判定、口径守卫、DPO 参考模型、GRPO MATH 支持与汇总逻辑）
experiments/eval/     全部逐题预测 jsonl（**入库**，可直接核对本文每个数字）
experiments/{sft,rft,dpo,grpo}/  模型 adapter 与 checkpoint（**不入库**，体积大；脚本可复现）
deploy/          服务化：serve.sh（服务器 vLLM 多 LoRA）、run_local.sh + local_server.py（本地 MPS 兜底）、
                  restore_adapters.sh（从备份恢复 adapter）、部署与口径说明
docs/            main-results（三套口径）、failure-analysis-test、issue-log、设计与数据溯源
demo/comparison.html  可交互逐题对比（13 个模型的分数 + 同题七模型回答），由 scripts/build_comparison_demo.py 生成
demo/index.html       早期探索：maj@8 推理时验证（HF 4bit 口径，非最终主线，数字勿与上表混看）
demo/live.html        实时对比页：连本地 vLLM 服务，同题并发问 5 个模型（口径与评测一致）
```

## 快速开始

```bash
python3.13 -m venv .venv && .venv/bin/pip install -e '.[dev,eval]'
.venv/bin/pytest -q                    # 124 passed，不需要 GPU

python scripts/prepare_data.py --dataset gsm8k
python scripts/build_sft_data.py --dataset gsm8k --split train
```

训练与评测另需 `.[train]`（torch / peft / trl / bitsandbytes），
在 Linux + NVIDIA GPU（12~24 GB）上验证；数据准备与 124 项单测可在 CPU / macOS 上直接运行。

训练（先 dry-run 校验配置与数据，不需要模型）：

```bash
python scripts/train_sft.py --config configs/sft_qwen3_4b_12gb.yaml --dry-run
python scripts/train_sft.py --config configs/sft_qwen3_4b_12gb.yaml
```

评测（两条后端，prompt 与判分完全共用）：

```bash
# 历史口径（HF 4bit，batch=1）
python scripts/evaluate_model.py --model-path /data/models/Qwen3-4B-Base \
  --adapter experiments/sft/qwen3-4b-gsm8k-sft-v3/checkpoint-400 --force-chat-template \
  --data-file data/raw/gsm8k/test.jsonl --dataset gsm8k --split test \
  --output experiments/eval/test-hf.jsonl

# 现行口径（vLLM bf16，1319 题约 3 分钟）
python scripts/evaluate_model.py --model-path /data/models/Qwen3-4B-Base \
  --adapter experiments/sft/qwen3-4b-gsm8k-sft-v3/checkpoint-400 --force-chat-template \
  --data-file data/raw/gsm8k/test.jsonl --dataset gsm8k --split test \
  --backend vllm --vllm-quantization none --output experiments/eval/vllm-test/sft.jsonl
```

换后端前先校准口径：

```bash
python scripts/compare_inference_backends.py \
  --baseline experiments/eval/sft-v3-ckpt400-dev200.jsonl \
  --candidate experiments/eval/sft-v3-ckpt400-dev200-vllm-bf16.jsonl --dataset gsm8k
```

## 服务化：两种运行方式，同一套接口

| 方式 | 一条命令 | 适用 |
|---|---|---|
| **服务器**（vLLM，推荐） | `bash deploy/serve.sh` | 有 16 GB NVIDIA 卡；2.7~4.3 秒/题 |
| **本地**（transformers + MPS） | `bash deploy/run_local.sh` | 服务器不可用时兜底；20~45 秒/题 |

两者都暴露 `/v1/models` 与 `/v1/completions`，`demo/live.html` 不需要改代码，只换端点。
解码与 prompt 复用同一份实现（greedy、同一 ChatML 模板、同一组停止词与 eos、同一个截断函数），
所以服务输出可以与文档分数对照；但**不能逐题核对**——在线内核（多 LoRA / MPS）与离线评测
存在少量确定性翻转，实测见 `deploy/README.md`。

本地版准备：`pip install -e '.[train]'` 并准备好训练产出的 LoRA adapter 权重即可运行。
两版都按需启停，不需要常驻。

## 数据与产物在哪

- **逐题预测**：`experiments/eval/`（HF 口径 dev）、`experiments/eval/vllm-dev200/`（bf16 dev）、
  `experiments/eval/vllm-test/`（GSM8K test 13 个模型）、`experiments/eval/vllm-math500/`（MATH-500 7 个核心模型）、`experiments/eval/vllm-math-dev/`（独立 MATH-dev 200 题选模预测）——每条含 `id / question / reference / prediction`，
  可用 `scripts/eval_predictions.py` 重新打分，本文所有准确率与 McNemar p 值都能从这些文件重算。
- **汇总表**：`results/`（summary / pairwise / 数据审计）。
- **模型权重**：不入库。训练配置与脚本在 `configs/`、`scripts/`，按「快速开始」可重训。
- **原始数据**：`data/` 不入库，由 `scripts/prepare_data.py` 从公开 GSM8K 生成。

## 文档导航

| 文档 | 内容 |
|---|---|
| `docs/main-results.md` | **结果汇总**：test 权威表 → MATH-500 跨分布 → 口径校准 → 历史基准 |
| `docs/math500-cross-domain-analysis.md` | MATH-500 跨分布分层拆解（Level 1–5 难度、7 学科与典型截断样例） |
| `docs/failure-analysis-test.md` | test 失败分析：抽取失败、错解污染、DPO 改变的是推理路径，含可复现的实例 |
| `docs/e0-failure-analysis.md` | Base 的 27 个抽取失败模式、判分口径敏感度、长度与正确率的关系 |
| `docs/eos-stop-diagnosis.md` | 停止符问题的定位过程（loss 按位置拆分 → 对照实验 → 换停止符） |
| `docs/experiment-design.md` | 实验设计初稿 + **计划 vs 最终执行**对照 |
| `docs/data-provenance.md` | 数据来源、许可证、切分、污染风险与有效性边界 |
| `docs/experiment-artifacts.md` | 资产台账：每个产物在哪、怎么复现、哪些入库 |
| `docs/issue-log.md` | 问题记录：现象 → 根因 → 修复 → 验证 → 教训（只追加） |

## 后续工作

1. **多 seed 重复**：为 A2 vs E2b 的 1.74pt（p=0.022）提供稳健性证据（3 个 seed × 2 组）；
2. **Long-CoT 冷启动 SFT + 大预算 RL**：`E4-MATH`（`E1-Mix → MATH L2–4 GRPO`，G=8）已验证换到难分布可把 `frac_reward_zero_std` 从 0.67 降到 0.254 且 GSM8K 无遗忘，但受限于 SFT 阶段的短 CoT 先验（均长 484–499 字符），120 步小预算 LoRA GRPO 的均长仅移至 505 字符，Level 5（0.2632 vs Base 0.4286）仍未恢复。后续需先以展开的 Long-CoT 轨迹做 SFT 冷启动（打破短输出先验），再叠加千步级在线 RL；
3. **DPO 扩到 300+ 对**：当前 79 对已到平台期，需要更多外部信号验证"信息来源决定天花板"。
