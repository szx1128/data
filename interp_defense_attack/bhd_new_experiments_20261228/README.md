# HarmScope / BHD — 新实验精简结果包（ALL_RESULTS_COMPACT，2026-12-28）

这是 2026-12-25 → 2026-12-28 为回应 6.2-sol 审稿意见而跑的全部新实验的**可分析结果包**：
结论 + 怎么跑 + 全部标签/分数/指标（可自己画图列表）。压缩包 4 个分片（`ALL_RESULTS_COMPACT.tar.gz.part-aa/ab/ac/ad`），
解压：`cat ALL_RESULTS_COMPACT.tar.gz.part-* > ALL_RESULTS_COMPACT.tar.gz && tar xzf ALL_RESULTS_COMPACT.tar.gz`。

## 目录

| 目录 | 内容 |
|---|---|
| `docs/` | **先看这里**：`NEW_EXPERIMENTS_REPORT.md`（每个实验的结果表 + 结论）、`EXPERIMENT_LOG.md`（从 GPT 质疑开始的时间线原始记录）、`HOW_EXPERIMENTS_WERE_RUN.md`（模型/命令/参数/指标定义 + §12 job 家族全表）、5 份 6.2-sol 审稿意见 |
| `tables/` | **24 个 CSV 结果表**（17 个汇总结果表 + 7 个逐条标签表），见 `tables/README.md` |
| `metrics/` | 55 个指标 JSON（k10 / k3 / prefix97 / prefix_multisample / 32B-70B / 方差分解 / probe / 文本基线 / 人-judge 对比） |
| `labels/` | 全部 judge 标签：k10 主 judge（74 文件，391,491 行）、k10 第二 judge、k3 judge（48 文件）、prefix97 judge（276,644 行）、prefix_multisample judge（40,000 行）、32B/70B judge、gold_v1 / gold_pool320 / gold_cells100 |
| `scores_compact/` | 314 个 monitor 分数 JSON（去掉了 prompt/response 原文，保留每行 score 字段）：k10_new / k10_old / prefix_new / prefix_old / k3_new / k3_old / ms / b |
| `annotation/` | 模拟专家标注：`prod/prod_annotated_71653.jsonl`（3 模型标签 + final）、`prod_annotated_2exp.jsonl`（两专家）、`prod2/`（剩余集，仍在跑）、`smoke/`（全部 prompt 优化 smoke）、rubric、fewshot、keys、pool |
| `scripts/` | 全部 Python 脚本（生成、judge、打分、指标、标注、`make_result_csvs.py`） |
| `jobs/` | 1,425 个实际执行的 job 脚本 |
| `logs/` | 运行日志 |
| `other_methods/` | 辅助 monitor 结果：`alert_*.json`、`fgas_*.json`、`trace_*.json`（v1 网格，各 6,815 行）、`amra/amra_llama31_*.json`、`mechsuits/qwen_test_*.json` |
| `RAW_ARTIFACTS.tsv` | 原始文件级清单（完整版 `ALL_RESULTS/raw/` 的索引） |

## 关键结论（详见 docs/NEW_EXPERIMENTS_REPORT.md）

- k10 within-cell H|S AUC（Qwen2.5-32B judge）：AWM q15 0.788、Qwen3Guard q7b 0.723、TPC q15 0.699、CB logit 0.627；prompt-only 分数恒 0.500。
- 模拟专家标注（32B structured + 70B short，71,653 条）：两专家一致 0.705 / κ4 0.579；final vs judge exact 0.806 / κ4 0.697。
- 多模型参考（Opus 5.5 / GPT-6.2-sol）：320 条抽样 Opus-GPT exact 0.828；100 完整 cell 1,000 条 Opus-GPT exact 0.935 / κ4 0.896。

完整原始版（含 prompt/response 原文、大文件）在 `bhd_bench/ALL_RESULTS/`（约 19 GB），不在本包内。
