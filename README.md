# LogGuard (R&D monorepo)

Experiment harness, evals, and Terminal-Bench work behind the production CLI.

**Canonical product docs:** [`releases/log-guard-v1.0.0/README.md`](releases/log-guard-v1.0.0/README.md) (plus `docs/` there). This root file is only the R&D monorepo pointer.

```bash
cd releases/log-guard-v1.0.0
pip install -e .
lg run --dry-run -- python -c "print('hello')"
```

Public product repo: [dmsavkov/Log-Guard](https://github.com/dmsavkov/Log-Guard).

## This repo

| Path | Role |
| --- | --- |
| `releases/log-guard-v1.0.0/` | Standalone MIT release |
| `src/log_guard/` | Monorepo sources + experiments |
| `project-intelligence/` | Architecture invariants & experiment ledger |
| `tests/` | Full monorepo tests (`uv run pytest tests/lg/ -q`) |

Requires Python **3.13.x**. Optional: `uv sync --group dev`.

## License

MIT (release package). See [`releases/log-guard-v1.0.0/LICENSE`](releases/log-guard-v1.0.0/LICENSE).
