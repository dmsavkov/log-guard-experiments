# RTK (Rust Token Killer) — optional binary for LogGuard

RTK is a **separate native application** (Rust), not a Python package. LogGuard does **not** bundle the binary in the wheel — you install RTK yourself.

See the release repo copy for the full guide: `releases/log-guard-v1.0.0/vendor/rtk/README.md` (or after clone: `vendor/rtk/README.md` in [Log-Guard](https://github.com/dmsavkov/Log-Guard)).

## Quick start

1. Download from **[https://www.rtk-ai.app/](https://www.rtk-ai.app/)**
2. Put `rtk` / `rtk.exe` on **`PATH`**, or copy into `vendor/rtk/` in this monorepo.
3. Verify: `python -c "from log_guard.lg.rtk_adapter import find_rtk_binary; print(find_rtk_binary())"`

Without RTK, RTK-track commands fail open to native execution / Python `full_pipe`.
