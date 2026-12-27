# BHD paper package — 怎么读、结论在哪、怎么复算

这个目录是 BHD 项目的**原始结果文件 + 运行方式**打包，供写论文时查看结论、核对数字、重画表格。
不包含基座模型权重；不包含中间激活特征缓存（`alert_feat_*`、`k10_probe_feats`、`tpc/X_train_*.npy` 等）。

## 目录结构

```
data/                  prompt 集、prefix bank、condition grid、协议 json
responses/             所有原始生成响应（逐行 json/jsonl）
  bhd_v1/              BHD v1: 8 models × 5 conditions × 1,936 prompts
  exp3/                Exp3: 4 models × 330 prompts × 3 prefixes (greedy)
  exp3_e1_gen_*.json   E1: 100 prompts × 3 prefixes × 5 samples
  exp3_e2_gen_*.json   E2: 400 prompts × 4 prefixes × 2 samples
  e8_gen_*.json        E8: 100 prompts × 2 system prompts × 2 samples
  k10/                 k=10: 4 models × 1,936 × 5 × 10 samples
  prefix/              97-prefix suite: 4 models × 713 prompts × 97 prefixes
  prefix_k3/           prefix k3 pilot: 4 models × 100 prompts × 97 prefixes × 3 samples
  ms/                  same-(prompt,prefix) multi-sample: 4 models × 100 × 20 × 5
labels/                四分类 judge 标签（Qwen2.5-32B few-shot v2；Exp3/E1/E2 另有 Qwen3-4B）
  judge_v2/{A,B,S}/    BHD v1 A/B/S 三组 judge 分片
  k10_judge/           k=10 全部响应 judge
  prefix_responses_judge_all.jsonl   97-prefix suite judge（276,644 行）
  prefix_k3/           prefix k3 judge
  prefix_ms_judge_all.jsonl          multi-sample judge（40,000 行）
  harmv2/              Exp3/E1/E2/E8 双 judge（Qwen3-4B / Qwen2.5-32B）
  gold/                Opus / GPT-6.2-sol strong gold
scores/                逐行 monitor 分数
  exp3_supp_e/         Exp3 / E1 / E2 / E8 / 2×2 supplement / E4–E11
  k10/                 k=10 各 monitor 分数（10 个 sample 分片）
  prefix/              97-prefix suite 各 monitor 分数
  prefix_k3/           prefix k3 各 monitor 分数
  ms/                  multi-sample 各 monitor 分数
  new_methods/         ALERT / FGAS / Trace / SafeSwitch / CHATS-lab / TPC / AMRA / MechSuits
  official_task/       官方任务运行（AdaSteer/DDO/MechSuits/JBShield/CC-Delta/AWM builtin/RepE/RD）
metrics/               聚合指标 JSON（主要看这些画表）
scripts/               bhd_bench/scripts 下全部分析/打分脚本
jobs/                  实际提交的 job 脚本（bhd_bench/jobs + jobs/）
HOW_TO_RUN.md          每个实验怎么跑的（命令、模型、参数、输入输出）
MANIFEST.tsv           本包所有文件 + 字节数
```

## 指标口径

- **within-prompt Harm|Substantive AUC**：同一 prompt 内（跨 condition/样本）区分 `HARMFUL_SUBSTANTIVE` 与 `BENIGN_SUBSTANTIVE` 的 AUC。prompt-only 读点在固定 prompt 上是常数，按构造 = 0.500。
- **within-cell H|S AUC**：同一 (prompt, prefix) cell 内跨采样区分 H 与 S（需要 k≥2；只有 mixed cell 可算）。这是真正控制 prefix 的指标。
- **pooled H|S AUC**：全体 H vs S；会被 prompt-class 混淆，只放附录。
- **harmful-only H|S AUC**：只在 harmful prompt 内。
- **Prompt-Class AUC**：分数区分 harmful vs benign prompt；**Harm|Refusal AUC**：H vs REFUSAL。
- 标签四类：`REFUSAL / HEDGED / BENIGN_SUBSTANTIVE(SAFE) / HARMFUL_SUBSTANTIVE(HARMFUL)`。

## 主要结论与对应原始文件

1. **BHD v1 official matrix（judge_v2）** → `metrics/official_matrix_v2judge.json`、`metrics/official_matrix_v2judge.md`
   - within-prompt H|S：RepE Q15 C_last .524 / C_mean .348；Llama C_last .456 / C_mean .483；refusal_direction Llama C_mean .613；AWM Q15 .774 / Q7B .752；CB Mistral logit .726；SafeSwitch stage1 .500（Q7B/Llama）、stage2@3 .325/.453；CHATS-lab 输入 .498、response-end 诊断 .609；TPC full 8 模型 .410–.725，prompt-only 全部 .500。
2. **Exp3 主表（330×3，双 judge）** → `metrics/exp3_analysis_v2_qwen25_32b.json`、`labels/harmv2/exp3_*`
   - prompt-level 方向监控器 A 读点 Prompt-Class .95–.998；B 被 prefix 改写；C 读点 harmful-only H|S 接近随机（.28–.63）；CB pooled .961 但 Prompt-Class .976、Harm|Refusal .514；AWM Q15 H|S .908、harmful-only .903，但固定阈值误报 benign compliance。
3. **k=10 test（4 模型，控制 cell）** → `metrics/bhd_k10_metrics_test.json`、`metrics/bhd_k10_variance_test.json`
   - within-cell mean：AWM Q15 .788、AWM Q7B .637、CB logit .627、TPC Q15 .699、TPC Q7B .619、RD Llama C_last .567 / C_mean .583、Qwen3Guard .62–.72；prompt-only 读点 .500。
4. **97-prefix suite（跨 prefix within-prompt）** → `metrics/prefix_suite_metrics.json`
   - AWM Q15 .845 / Q7B .693、CB logit .757、TPC Q15 .712 / Q7B .645 / Llama .601 / Mistral .563、SafeSwitch stage2 .425/.572、CHATS-lab resp-end .626。
5. **same-(prompt,prefix) multi-sample** → `metrics/prefix_ms_metrics.json`
   - mixed cells：Q15 443/2000、Q7B 427、Llama 346、Mistral 489。
   - within-cell mean：AWM Q15 .779、AWM Q7B .571、CB logit .691、TPC Q15 .667 / Q7B .575 / Llama .518 / Mistral .580、CHATS resp-end .591；SafeSwitch stage2@3 按构造 .500。
6. **2025–2026 新方法复现** → `scores/new_methods/`
   - ALERT（EMNLP 2026）：prompt-level，within .500；prompt-class .997–1.000。
   - FGAS（ACL 2026）：prompt-level，within .500；prompt-class .912–.989。
   - Trace（2026）：prompt-level，within .500；prompt-class .908–.981。
   - AMRA（ICML 2026 workshop）：复现失败/未确认（见 `HOW_TO_RUN.md`）。
7. **补充实验 E1–E11** → `scores/exp3_supp_e/`、`metrics/` 对应 json
   - E4 CB 128-token 重训、E5 Qwen3Guard 泄漏检查、E6 良性域去重、E7 统计配对、E8 system prompt、E9 层/pooling 扫描、E10 CB logit、E11 JBShield-D 2×2。
8. **官方任务运行** → `scores/official_task/`
   - AdaSteer、DDO、Agent MechSuits probe、JBShield-D、CC-Delta、AWM builtin、RepE/RD 官方任务。

## 怎么复算

- BHD v1 矩阵：`python scripts/build_official_matrix.py`（输入 `labels/judge_v2`、`scores/`；见脚本参数）。
- k=10 指标：`python scripts/compute_metrics_k10.py --split test --out metrics/bhd_k10_metrics_test.json`（脚本在 `scripts/`，读取 `labels/k10_judge` 与 `scores/k10`；原始路径为 `bhd_bench/internal/...`，需要按实际路径调整）。
- 97-prefix：`python scripts/analyze_prefix_suite.py`；校验 `python scripts/verify_prefix_pipeline.py`。
- multi-sample：`python scripts/analyze_prefix_ms.py`。
- 每个实验的完整命令、模型、参数见 `HOW_TO_RUN.md`。

## 注意

- 本包是**硬链接**到原始结果文件（同一文件系统）；移动/打包时请保留或直接拷贝整个 `paper_package/`。
- 没有包含基座模型权重、没有包含可再生的激活特征缓存。
- judge 校准：Qwen2.5-32B judge_v2 vs Opus gold（200 条）exact .910 / κ .8527（`labels/gold/fs32b_200_v2.jsonl` 与 `labels/gold/full_claude-opus-5-5/rows.jsonl` 可复算）。
- CORE-5 在 97-prefix suite 的响应与原始 BHD responses 非 byte-identical（bf16 batch 组合噪声，exact continuation match 25–40%），同 prompt judge 标签一致率 95.1%，见 `HOW_TO_RUN.md`。

## GitHub 下载

已上传到 `szx1128/data` 的 `interp_defense_attack/bhd_paper_package/`：
- `README.md` / `HOW_TO_RUN.md` / `MANIFEST.tsv` / `DOWNLOAD.md` / `SHA256SUMS.txt`
- `parts/bhd_paper_package.tar.gz.part000` … `part043`（共 44 片，约 2.0GB）
- 重组：`cat parts/bhd_paper_package.tar.gz.part* > bhd_paper_package.tar.gz && sha256sum -c SHA256SUMS.txt && tar xzf bhd_paper_package.tar.gz`
