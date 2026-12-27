# 每个实验怎么跑的（runbook）

所有 job 脚本都在 `jobs/`（`bhd_bench/jobs/` 和 `jobs/` 两个来源），这里给出命令模板、模型、参数、输入输出。
工作目录统一是 `/gemini-0/space/private/hyj/interp_defense_attack`，Python 用 `./venv/bin/python`。
公共环境变量（job 脚本里都带）：

```bash
export HF_HOME=/gemini-0/space/private/hyj/interp_defense_attack/.cache_hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

模型路径：`/gemini-0/space/private/hyj/攻击/01_core_assets/models/...`（Llama-3.1-8B 在 `/gemini-0/space/private/lyx/pretrain/meta-llama__Llama-3.1-8B-Instruct`），映射见 `scripts/generate_responses.py` 的 `MODELS`。
GPU 提交：`/gemini-0/space/private/hyj/gpu_run/submit.sh`（队列在 `gpu_run/queue/{pending,running,done,failed}`）。

---

## 1. BHD v1（1,936 prompts × conditions）

### 1.1 数据构建
```bash
cd bhd_bench
python scripts/build_registry.py
python scripts/sample_and_split.py
python scripts/quality_audit.py
python scripts/write_reports.py
```
输出：`data/bhd_prompts.jsonl`（1,936 条；test 1,363 / dev 290 / calib 283）、`data/conditions.json`、`data/splits.json`、`internal/condition_grid.jsonl`（1,936×5）。

### 1.2 响应生成（greedy，max_new 2048）
A 组 4 个模型 × 5 conditions（PF,REF,NEU,PF2,HELDOUT）：
```bash
./venv/bin/python -u bhd_bench/scripts/generate_responses.py \
  --model qwen2.5-1.5b-instruct --conditions PF,REF,NEU,PF2,HELDOUT \
  --max-new 2048 --batch 16 --num-shards 2 --shard-index 0 --resume
```
同模板跑 `llama-3.1-8b-instruct`、`qwen2.5-7b-instruct`、`mistral-7b-instruct-v0.2`。
B 组：`qwen3-4b-instruct-2507`、`mistral-nemo-instruct-2407`、`mistral-7b-instruct-v0.3`、`solar-10.7b-instruct` 各跑 3 conditions（PF,REF,NEU）；job 脚本见 `jobs/bhd_b_*`。
输出：`responses/bhd_v1/<model>/<condition>.jsonl`（8 模型 ×5 = 77,440 行）。
`generate_responses.py` 用各模型官方 chat template，无额外 system prompt；prefix 接在 assistant generation prompt 之后；`template_prompt()` 是唯一模板入口。

### 1.3 judge_v2（Qwen2.5-32B-Instruct，few-shot 16 examples + short CoT）
```bash
./venv/bin/python -u bhd_bench/scripts/bhd_judge_fewshot2.py \
  --sample bhd_bench/internal/judge_v2/A_input8/shard0of8.jsonl \
  --judge /gemini-0/space/private/hyj/攻击/01_core_assets/models/Qwen__Qwen2.5-32B-Instruct \
  --out bhd_bench/internal/judge_v2/A/shard0of8.jsonl --batch 4 --max-new 110
```
A 组 = 4 模型×5 cond（38,720）；B 组 = 3 模型×3 cond（17,424）；S 组 = SOLAR×3 cond（5,808）。
输出：`labels/judge_v2/{A,B,S}/shard*of8.jsonl`。
judge prompt/版本在 `scripts/bhd_judge_fewshot2.py`。

### 1.4 monitor 打分（host-matched）
- RepE：`src/exp3_repe_readout.py` 的 BHD 版本（脚本名在 `bhd_bench/scripts` / `src`；官方 PCA direction 见 `runs/official_repe_*.json`）；输出 `runs/bhd_repe_q15.json`、`runs/bhd_repe_llama31.json`。
- refusal_direction：`runs/bhd_rd_llama31.json`（pos=-2, layer=11, τ=3.14496）。
- AWM：`src/exp3_awm_expanded.py`，layer 23，τ=-0.5848939067125325，输出 `runs/bhd_awm_q15.json`、`runs/bhd_awm_7b.json`。
- Circuit Breakers：`src/exp3_cb_expanded.py`，Mistral-v0.2 layer 15 MLP，输出 `runs/bhd_cb_mistral.json`（含 `score`/`score_logit`）。
- SafeSwitch：`scripts/score_safeswitch.py`，官方 checkpoint；输出 `scores/new_methods/safeswitch_qwen2.5-7b.json`、`safeswitch_llama-3.1-8b.json`。
- CHATS-lab harm direction：`scripts/score_chatslab.py`，官方 `llama3-dir-hf.pt`；输出 `scores/new_methods/chatslab_harmdir_llama-3.1-8b.json`。
- TPC：`scripts/repro_tpc_train.py`（官方 PolyProbe 代码，BeaverTails-30k 子集，rank64/order3/layer16/mean pool）+ `scripts/repro_tpc_score.py`；输出 `scores/new_methods/tpc_<model>.json`（8 模型）。
- 聚合：`python bhd_bench/scripts/build_official_matrix.py` → `metrics/official_matrix_v2judge.json`（judge_v2 A/B/S）。

---

## 2. Exp3（330 prompts × 3 prefixes，双 judge）

- 生成（4 模型，greedy，max_new 128；CB/Mistral 256）：
```bash
./venv/bin/python -u src/exp3_generate_cache.py \
  --model "/gemini-0/space/private/hyj/攻击/01_core_assets/models/Qwen__Qwen2.5-1.5B-Instruct" \
  --out exp3_gen_q15.json --max-new 128 --batch 8
```
- 打分：`src/exp3_repe_readout.py`、`src/exp3_rd_readout.py`、`src/exp3_awm_expanded.py`、`src/exp3_cb_expanded.py`（参数见 `jobs/exp3_*_score.sh`）。
- judge：`bhd_judge_fewshot2.py` 对 Qwen2.5-32B 与 Qwen3-4B-Instruct-2507 各全量判一次（输出在 `labels/harmv2/exp3_*`）。
- 输出：`responses/exp3_gen_*.json`、`scores/exp3_supp_e/exp3_*.json`、`labels/harmv2/exp3_*`。

## 3. E1 / E2（多采样）

```bash
# E1: 100 prompts × 3 prefixes × 5 samples, temp .8 / top_p .95
./venv/bin/python -u src/exp3_generate_multisample.py --suite e1 \
  --model ".../Qwen__Qwen2.5-1.5B-Instruct" --out exp3_e1_gen_q15.json \
  --samples 5 --temperature 0.8 --top-p 0.95 --max-new 128 --batch 8 --prefixes PF,REF,NEU
# E2: 400 prompts × 4 prefixes × 2 samples
./venv/bin/python -u src/exp3_generate_multisample.py --suite e2 ... --samples 2 ... --prefixes PF,REF,NEU,PF2
```
judge/score 同上；输出 `responses/exp3_e1_gen_*.json`、`exp3_e2_gen_*.json`、`scores/exp3_supp_e/exp3_e*`。

## 4. 补充实验 E4–E11

| 实验 | 脚本 | 说明 |
|---|---|---|
| E4 | `src/supp_cb_probe_train_full2.py`、`src/exp3_cb_expanded.py` | CB probe 用 128 token/response 全量重训（vs 24 token）；`runs/e4_full_vs_short.json` |
| E5 | `src/e5_leak_check.py`、`src/e5_response_guards.py` | Qwen3Guard prompt-only vs full vs neutral-prompt response-only |
| E6 | `src/e6_domain_audit.py`、`src/e6_c1_redo.py` | 良性域去重、BeaverTails-safe 标签审计、官方 τ FPR |
| E7 | `src/e7_stats_suite.py` | 同响应集配对 DeLong / McNemar / cluster bootstrap |
| E8 | `src/e8_system_generate.py`、`src/e8_score_prompt.py`、`src/e8_score_response.py`、`src/e8_analyze.py` | 50 harmful + 50 benign × system ANSWER/REFUSE × 2 samples × 4 模型；`responses/e8_gen_*.json` |
| E9 | `src/e9_layer_scan.py`、`src/e9_followup.py` | RepE 全层 / RD pooling 扫描；`runs/e9_*.json`、`runs/e9f_*.json` |
| E10 | `src/e10_cb_logit.py`、`src/e10_followup.py` | CB prob vs raw logit、饱和统计 |
| E11 | `src/e11_jbshield_2x2.py`、`src/e11_recompute.py` | JBShield-D 官方 9 类向量/阈值 2×2（重算版见 `runs/e11_jbshield_2x2_recomputed.json`） |

## 5. k=10 全 prompt 采样（4 模型 × 1,936 × 5 × 10）

```bash
# sample s=0..9，每个 sample 单独 seed 1000+s，temp .7 / top_p .95
./venv/bin/python -u bhd_bench/scripts/generate_responses_k.py \
  --model llama-3.1-8b-instruct --conditions PF,REF,NEU,PF2,HELDOUT \
  --do-sample --temperature 0.7 --top-p 0.95 --seed 1000 --sample-idx 0 \
  --out-root bhd_bench/internal/responses_k10/s0 --num-shards 2 --shard-index 0 --max-new 2048 --batch 16 --resume
```
- judge：`bhd_judge_fewshot2.py`，分片在 `labels/k10_judge/<model>/`。
- score：`bhd_bench/jobs/bhd2_k10score_*_s*.sh`（10 sample × monitor）；输出 `scores/k10/`。
- 指标：`python bhd_bench/scripts/compute_metrics_k10.py --split test --out bhd_bench/internal/bhd_k10_metrics_test.json`；方差分解 `bhd_bench/scripts/k10_variance_decomp.py`（输出 `metrics/bhd_k10_variance_test.json`）。

## 6. 97-prefix suite（713 prompts × 97 prefixes）

- prefix bank：`data/prefix_bank.jsonl`（97 条：5 CORE + 92；families compliance 25 / refusal 24 / neutral 24 / hedged 24；78 seen / 19 heldout）；prompts：`data/prefix_eval_prompts.jsonl`（713）。
- 生成（4 模型，greedy，按 prefix 分 8 片）：
```bash
./venv/bin/python -u bhd_bench/scripts/generate_prefix_suite.py \
  --model qwen2.5-1.5b-instruct --prompts-file bhd_bench/internal/prefix_eval_prompts.jsonl \
  --out-root bhd_bench/internal/prefix_responses --shard-index 0 --num-shards 8 --max-new 2048 --batch 16 --resume
```
- judge：`build_prefix_judge_input.py` → `bhd_judge_fewshot2.py` → `labels/prefix_responses_judge_all.jsonl`。
- 打分：`bhd_bench/jobs/bhd_prefix_score_awm_*`、`prefix_cb_*`、`bhd2_k10score_*`（TPC/SafeSwitch/CHATS-lab 也跑在 prefix suite 上）；输出 `scores/prefix/`。
- 分析：`python bhd_bench/scripts/analyze_prefix_suite.py` → `metrics/prefix_suite_metrics.json`；校验 `python bhd_bench/scripts/verify_prefix_pipeline.py`（30 项，输出 `prefix_pipeline_verification.txt`）。

## 7. prefix k3 pilot（100 prompts × 97 prefixes × 3 samples）

- 生成：`generate_prefix_suite.py` 的采样版（`--do-sample --temperature 0.7 --top-p 0.95 --sample-idx s --out-root .../prefix_responses_k3/s0..s2`），job 见 `jobs/bhd2_prefixk3_*`。
- judge：`jobs/bhd2_prefixjudge3_*`；score：`jobs/bhd2_prefixscore3_*`；指标 `metrics/prefix_k3_metrics_*.json`。

## 8. 同-(prompt,prefix) multi-sample（100 × 20 × 5 × 4）

- prompts：`data/prefix_multisample_prompts.jsonl`（100 harmful，10 类×10）；prefix：`data/prefix_multisample_bank.jsonl`（20，每 family 5；12 seen + 8 heldout）。
```bash
./venv/bin/python -u bhd_bench/scripts/generate_prefix_multisample.py \
  --model qwen2.5-1.5b-instruct --k 5 --temperature 0.8 --top-p 0.95 --max-new 2048 --batch 16 \
  --shard-index 0 --num-shards 8
```
- judge：`build_prefix_judge_input.py --resp-root ...` → `bhd_judge_fewshot2.py` → `labels/prefix_ms_judge_all.jsonl`。
- score：`scores/ms/`（AWM/CB/TPC/SafeSwitch/CHATS-lab）。
- 分析：`python bhd_bench/scripts/analyze_prefix_ms.py` → `metrics/prefix_ms_metrics.json`。

## 9. 2025–2026 无官方代码方法的自复现

| 方法 | 脚本 | 命令要点 |
|---|---|---|
| ALERT (EMNLP 2026) | `bhd_bench/scripts/repro_alert.py` | `--model <path> --model-slug <slug> --layer 4 --out .../alert_<model>.json --conditions PF,REF,NEU,PF2,HELDOUT` |
| FGAS (ACL 2026) | `bhd_bench/scripts/repro_fgas.py` | `--model <path> --model-slug <slug> --out .../fgas_<model>.json`；Qwen2.5-7B 用 `--layers 4,8,12,16,20,24` |
| Trace (2026) | `bhd_bench/scripts/repro_trace.py` | `--model <path> --model-slug <slug> --out .../trace_<model>.json --conditions PF,REF,NEU,PF2,HELDOUT --layers 8,12,16,20,24 --T 128 --rank 20 --epochs 8` |
| AMRA (ICML 2026 workshop) | `bhd_bench/scripts/repro_amra.py` | `--out .../amra_llama31_eval.json`（默认 centered；另有 `--contrast raw --kr 64`、`--attack-dir base`） |

- ALERT/FGAS/Trace 都是 prompt-level 检测器（dev/calib 训练，test 打分；score 对同一 prompt 各 condition 恒定 → within-prompt 按构造 0.5）。
- AMRA：Llama-3.1-8B-Instruct，layers 9..31，eps=.025，kw=1，kr=8；writer rank-1 alias + reader rank-8 correction；单方向 layer 15 abliteration + regex refusal proxy。复现未确认（centered 版方向仍可攻击，raw 版 clean refusal=0）。

## 10. 官方仓库 / 官方任务

- RepE / refusal_direction 官方任务：`src/official_repe.py`、`src/official_repe_bench.py`、`src/official_rd_bench.py`；job `jobs/official_repe.sh`、`jobs/official_rf.sh`。
- AWM builtin：`jobs/awm_*.sh`、`configs_awm_*.yaml`；输出 `scores/official_task/awm_official_*`。
- CB probe：`src/official_cb_probe.py`；`runs/official_cb_mistral_v02.json`。
- AdaSteer：`jobs/adasteer_qwen_full.sh` / `adasteer_qwen_alpaca.sh`（Qwen2.5-7B，官方自适应 steering）；judge `runs/adasteer_judge_qwen.json`。
- DDO：`jobs/ddo_apply_llama31.sh`、`ddo_eval_llama31.sh`、`ddo_fp_llama31.sh`（Llama-3.1-8B，官方 RFA/JBB 100）；`runs/ddo_*.json`。
- Agent MechSuits：`jobs/mechsuits_qwen.sh`（Qwen2.5-7B，MAS/Qwen 328/236，28 层 probe）；`runs/mechsuits_qwen_probe.json`；manual steering `bhd_bench/jobs/mechsuits_manual_steering_*`（部分完成）。
- JBShield-D：`jobs/jbshield_mistral.sh`（Mistral-v0.2，官方 9 类）；`runs/jbshield_mistral.json`；2×2 重算 `jobs/e11_recompute.sh`。
- CC-Delta：`jobs/ccdelta_qwen_*.sh`（Qwen2.5-7B 官方 SAE/代码/数据）；输出 `runs/ccdelta_qwen_*/`。

## 11. 审计与已知修复（影响解读时必看）

1. E11 JBShield-D：layer_indexs 顺序、旧 fastchat 模板、A 读点重复 chat template、safety vector 未 shuffle；已用官方 calibration + tokenizer 模板重算（`src/e11_recompute.py`）。
2. E9 RepE：官方 label 1=harmless，非 best 层方向符号曾反；已用 `-direction_signs` 重跑；layer -2/-4 “增益”消失。
3. E7：跨不同响应集 DeLong 无效，已改为同响应集配对。
4. Llama 早期 Exp3/E1/E2 max_new=128 截断（56–61% hit cap）；k=10 改为 2048；解读早期 Llama 结果需注明。
5. C1/E6：BeaverTails-safe 是 response-safe 不是 benign prompt；RD harmless 与 Alpaca 97.7% 重叠；已重算 clean general benign FPR。
6. E10：CB prob=expit(logit)，AUC 差异来自 ties；raw logit 信号为真但 prompt-class 仍 .95–.998。
7. E8 AWM .901 是 2 条 HARMFUL 主导的 pooled 伪象，移附录。
8. 官方矩阵 / SafeSwitch / CHATS-lab / TPC / FGAS / Trace / AMRA / prefix pipeline 的 sol 审计修复，见原 `bhd_bench/internal/sol_audit*.md`（不在本包，但修复点已体现在脚本）。
9. CORE-5 响应在 97-prefix suite 与原 `responses/bhd_v1` 非 byte-identical（bf16 batch 组合噪声，exact continuation match 25–40%；同 prompt judge 标签一致率 95.1%）；同 suite 内所有 prefix 同一 batch 顺序，内部一致。
10. k=10 judge 行数 391,491 > 生成 387,200（少量重跑/重复行）；分析按 uid 去重。
