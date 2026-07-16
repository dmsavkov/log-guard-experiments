# Vendored RTK binary

Place platform-specific `rtk` / `rtk.exe` here (or under `bin/`).

LogGuard invokes `rtk <args>` with `RTK_TEE_DIR=~/.logguard/<id>/` when a command routes to `rtk_lossless` or `rtk_fast`.

If no binary is present, RTK-track commands fall through to native execution / full pipeline (fail-open).

Download: https://www.rtk-ai.app/
