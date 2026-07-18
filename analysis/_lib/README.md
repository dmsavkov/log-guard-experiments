# LogGuard analysis

## Layout

| Path | Role |
|------|------|
| `analysis/_lib/` | Reusable helpers (`tb_run_audit.py` for TB Harbor audits, metrics, plots) |
| `analysis/exploratory/` | One-off investigation scripts |
| `analysis/exploratory/data/` | Ephemeral JSON artifacts (gitignored) |
| `analysis/reports/` | Durable markdown reports (often gitignored locally) |

## Run paths

| Context | Format |
|---------|--------|
| `collect_llm_report` CLI args | `results/v0.2/<experiment>/<timestamp>` |
| `leaderboard.csv` `run_dir` | `v0.2/<experiment>/<timestamp>` (no `results/` prefix) |

## Essential columns

Judge scores → executor tokens → **`pipeline_elapsed_sec`** (all phases except judge) → **`log_input_chars`** + **`distilled_chars`** → model/backend.

## Main plot

`analysis/plots/compare/main.png` — tokens vs judge score; dot color = **log10(pipeline ms)**, judge time excluded.

## Commands

```powershell
python analysis/leaderboard.py --topic v0.2 --compact
python analysis/collect_llm_report.py results/v0.2/baseline_filtered/20260628T210529Z
.\scripts\collect_report.ps1 results/v0.2/baseline_filtered/20260628T210529Z
```

PowerShell: use `` ` `` for line breaks, not `^` (that is cmd.exe). Always include `analysis/` and `.py` when calling scripts directly.
