# Analysis changelog

## 2026-06-29 — Initial LogGuard port

- `leaderboard.py`: scan `results/**/metrics.json` → `analysis/leaderboard.csv` + comparison plots
- `collect_llm_report.py`: bundle judge feedback, config variance, distillation excerpts
- Metrics envelope: `phases.filter|distill|map|reduce|drain|anomaly|judge`
- Primary ranking: `judge_overall_score`; highlight threshold: overall > 5
