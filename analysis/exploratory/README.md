"""Exploratory Terminal-Bench analyses.

Scripts live here. Reusable helpers go in ``analysis/_lib/``
(especially ``tb_run_audit.py``). Write ephemeral JSON under ``data/``
(gitignored).

Examples (prefer ``uv run lg run`` for long stdout):

```bash
uv run lg run -- python analysis/exploratory/assess_core_runs.py
uv run lg raw <id>   # if the summary hides details
```
"""
