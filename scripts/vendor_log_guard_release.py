#!/usr/bin/env python3
"""Build minimal standalone log-guard v1.0.0 production package."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "releases" / "log-guard-v1.0.0"
PKG = ROOT / "scripts" / "release_pkg"

PREPROCESS_FILES = [
    "block_chunk.py",
    "char_clean.py",
    "chars_v22_config.py",
    "dedup.py",
    "dict_lark.py",
    "drain_config.py",
    "drain_dedup.py",
    "drain_kv_merge.py",
    "ghost_cluster_mask.py",
    "ghost_projection.py",
    "inline_drain.py",
    "inplace_sanitize.py",
    "mid_char_clean.py",
    "path_prune.py",
    "pipe_config.py",
    "pytest_block_extract.py",
    "soft_clean_v22.py",
    "stacktrace_extract.py",
    "temporal_strip.py",
    "value_extract.py",
    "value_extract_v18.py",
    "value_paste.py",
    "value_store.py",
    "vocab.py",
]

LG_FILES = [
    "cli.py",
    "classify.py",
    "debug_cmd.py",
    "executor.py",
    "history.py",
    "passthrough.py",
    "preprocess_input.py",
    "pytest_summary.py",
    "reader.py",
    "rtk_adapter.py",
    "runner.py",
    "session.py",
    "simple_green.py",
    "stats.py",
    "storage.py",
    "telemetry.py",
    "track_config.py",
    "tracks.toml",
    "v23_config.py",
    "warning_handling.py",
    "__init__.py",
]

SOTA_EVALS = ["10", "linux"]


def _rm_tree(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.is_file():
        path.unlink(missing_ok=True)


def _copy_preprocess() -> None:
    src_root = ROOT / "src" / "log_guard" / "preprocess"
    dest_root = RELEASE / "src" / "log_guard" / "preprocess"
    dest_root.mkdir(parents=True, exist_ok=True)
    init = src_root / "__init__.py"
    if init.is_file():
        shutil.copy2(init, dest_root / "__init__.py")
    for name in PREPROCESS_FILES:
        shutil.copy2(src_root / name, dest_root / name)


def _copy_lg() -> None:
    src_root = ROOT / "src" / "log_guard" / "lg"
    dest_root = RELEASE / "src" / "log_guard" / "lg"
    dest_root.mkdir(parents=True, exist_ok=True)
    for name in LG_FILES:
        shutil.copy2(src_root / name, dest_root / name)
    shutil.copy2(PKG / "src" / "log_guard" / "lg" / "pipeline.py", dest_root / "pipeline.py")


def _copy_production_core() -> None:
    pkg_files = (
        "src/log_guard/__init__.py",
        "src/log_guard/distill.py",
        "src/log_guard/logging_config.py",
        "src/log_guard/io_config.py",
        "src/log_guard/prompt.py",
        "src/log_guard/pipeline/__init__.py",
        "src/log_guard/pipeline/assembly.py",
        "src/log_guard/pipeline/config.py",
        "src/log_guard/pipeline/passthrough.py",
        "src/log_guard/pipeline/snapshots.py",
        "src/log_guard/pipeline/stages.py",
        "src/log_guard/pipeline/v23_runner.py",
    )
    for rel in pkg_files:
        src = PKG / rel
        dest = RELEASE / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    shutil.copy2(ROOT / "src" / "log_guard" / "log_prep.py", RELEASE / "src" / "log_guard" / "log_prep.py")


def _bundle_quality_fixtures() -> None:
    raw_dest = RELEASE / "tests" / "fixtures" / "eval_raw"
    raw_dest.mkdir(parents=True, exist_ok=True)
    for eval_id in SOTA_EVALS:
        src = ROOT / "data" / "eval_1" / "raw" / f"{eval_id}.txt"
        if src.is_file():
            shutil.copy2(src, raw_dest / f"{eval_id}.txt")

    for eval_id in SOTA_EVALS:
        sota_inter = (
            ROOT
            / "results"
            / "v0.23"
            / "v23_full_pipe_baseline_v3"
            / eval_id
        )
        if not sota_inter.is_dir():
            continue
        run_dirs = sorted(sota_inter.iterdir(), reverse=True)
        for run_dir in run_dirs:
            inter = run_dir / "intermediate"
            if inter.is_dir() and (inter / "08_post_assembly.txt").is_file():
                dest = RELEASE / "tests" / "fixtures" / "expected" / eval_id
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(inter, dest)
                break


def _write_pyproject() -> None:
    (RELEASE / "pyproject.toml").write_text(
        """[project]
name = "log-guard"
version = "1.0.0"
description = "LogGuard CLI — v3 log compression for coding agents"
readme = "README.md"
license = "MIT"
license-files = ["LICENSE"]
requires-python = ">=3.12.1,<3.14"
authors = [{ name = "LogGuard contributors" }]
keywords = ["logs", "compression", "cli", "agents", "gemini"]
dependencies = [
    "drain3>=0.9.11",
    "google-genai>=1.0.0,<3",
    "lark>=1.1.0,<2",
    "loguru>=0.7.0,<1",
    "python-dotenv>=1.0.0,<2",
    "scikit-learn>=1.4.0,<2",
    "tenacity>=8.0.0,<10",
]

[project.scripts]
lg = "log_guard.lg.cli:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.sdist]
include = [
    "/src",
    "/LICENSE",
    "/README.md",
    "/.cursorrules",
    "/.env.example",
]

[tool.hatch.build.targets.wheel]
packages = ["src/log_guard"]

[tool.hatch.build.targets.wheel.force-include]
"src/log_guard/lg/tracks.toml" = "log_guard/lg/tracks.toml"

[tool.uv]
package = true

[dependency-groups]
dev = [
    "pytest>=8.0.0",
]
""",
        encoding="utf-8",
    )


def _write_readme() -> None:
    (RELEASE / "README.md").write_text(_README, encoding="utf-8")


_README = '''# LogGuard CLI (`lg`) v1.0.0

Standalone production package for the LogGuard v3 log compression CLI.

**License:** MIT (see `LICENSE`)

## Install

### Recommended: editable install (development & daily use)

From this directory:

```bash
pip install -e .
```

Ensure the Python **Scripts** directory is on your `PATH`:

| OS | Typical location |
| --- | --- |
| Windows | `%USERPROFILE%\\.local\\bin` or `<venv>\\Scripts` or `Python313\\Scripts` |
| Linux / macOS | `~/.local/bin` or `<venv>/bin` |

Verify:

```bash
lg --help
lg run --dry-run -- python -c "print('hello')"
```

Expected: `[LogGuard:abcd]` then `hello`.

**Git install (same result, no clone required for end users):**

```bash
pip install -e "git+https://github.com/dmsavkov/Log-Guard.git@main"
```

### Wheel / PyPI-style install

```bash
pip install path/to/log_guard-1.0.0-py3-none-any.whl
# or: pip install git+https://github.com/dmsavkov/Log-Guard.git@main
lg run -- python -c "print('hello')"
```

### Optional: uv for locked dev deps only

`uv` is **not** required to run `lg`. Use it only if you want a locked dev environment:

```bash
uv sync --group dev
uv run pytest tests/lg/ -q
```

## Commands

| Command | Description |
| --- | --- |
| `lg run [--dry-run] [--shell] [--] <cmd...>` | Run command, compress stdout |
| `lg read <file>` | Compress a log file |
| `lg raw <id>` | Full uncompressed output |
| `lg get <id> <hashes...>` | Extract `[#N]` values |
| `lg stats` | Compression dashboard |
| `lg history [-n N]` | Recent runs (default last 10) |
| `lg debug <id> [file]` | Per-stage debug files |

Use `--dry-run` to skip Gemini (deterministic stages only).

## Storage

Default artifact root: `~/.logguard`

```
~/.logguard/<id>/
├── raw.txt, lg, values.json, meta.json
└── intermediate/   # per-stage debug files (lg debug)
```

Override:

```bash
export LOGGUARD_HOME=/path/to/artifacts
```

Or set `LOGGUARD_HOME` in `.env` (loaded automatically).

## Environment

| Variable | Default | Purpose |
| --- | --- | --- |
| `LOGGUARD_HOME` | `~/.logguard` | Root folder for saved run artifacts |
| `GOOGLE_API_KEY` | — | Live Gemini distillation on long logs |
| `USE_LLM_SUMMARIZATION` | `true` | Set `false` to skip Gemini distill (like `--dry-run`) |
| `LOGGUARD_VERBOSE` | off | Set `1` to show pipeline logs on stderr |

## Testing

With `lg` installed editable (`pip install -e .`):

```bash
pip install pytest
pytest tests/lg/ -q
```

Or via uv lockfile:

```bash
uv sync --group dev
uv run pytest tests/lg/ -q
```

Golden refresh: `pytest tests/lg/ --golden-update`

## Agent usage

See [`.cursorrules`](.cursorrules) — prefix commands with `lg run` (not `uv run lg`).
'''


def _write_env_example() -> None:
    (RELEASE / ".env.example").write_text(
        "# Artifact storage root (default: ~/.logguard)\n"
        "# LOGGUARD_HOME=\n"
        "\n"
        "# Live Gemini distillation on MEDIUM/FULL logs\n"
        "GOOGLE_API_KEY=\n",
        encoding="utf-8",
    )


def _write_conftest() -> None:
    (RELEASE / "tests" / "conftest.py").write_text(
        '''"""Pytest setup for standalone log-guard release."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--golden-update", action="store_true", default=False)


@pytest.fixture
def golden_update(request: pytest.FixtureRequest) -> bool:
    return bool(request.config.getoption("--golden-update"))
''',
        encoding="utf-8",
    )


def _copy_tests() -> None:
  test_names = [
      "test_cli_integration.py",
      "test_debug.py",
      "test_header.py",
      "test_history.py",
      "test_passthrough.py",
      "test_pipeline.py",
      "test_runner.py",
      "test_stats.py",
      "test_storage.py",
      "test_v23_golden_dry.py",
  ]
  src_lg = ROOT / "tests" / "lg"
  dest_lg = RELEASE / "tests" / "lg"
  dest_lg.mkdir(parents=True, exist_ok=True)
  for name in test_names:
      text = (src_lg / name).read_text(encoding="utf-8")
      if name == "test_pipeline.py":
          text = text.replace(
              "from log_guard.lg.v23_config import build_v23_full_pipe_baseline_v3_cfg",
              "from log_guard.pipeline.config import build_v3_config",
          )
          text = text.replace("build_v23_full_pipe_baseline_v3_cfg()", "build_v3_config()")
          text = text.replace(
              '''def test_v23_config_matches_registry():
    from experiments.registry import EXPERIMENTS

    built = build_v3_config()
    registered = EXPERIMENTS["v23_full_pipe_baseline_v3"]
    for key, value in built.items():
        assert registered.get(key) == value, key
''',
              '''def test_v3_config_invariants():
    built = build_v3_config()
    assert built["length_route_v23"] is True
    assert built["payload_mode"] == "ghost_projection"
''',
          )
          text = text.replace(
              "def test_v23_config_matches_registry():",
              "def test_v3_config_invariants():",
          )
          text = text.replace(
              "from log_guard.terminal_bench.compress import compress_terminal_stdout\n",
              "",
          )
          text = text.replace(
              '''def test_very_short_route_dry():
    raw = tiny_trace_text()
    result = compress_terminal_stdout(raw, dry_run=True, preliminary=True)
''',
              '''def test_very_short_route_dry(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGGUARD_HOME", str(tmp_path))
    raw = tiny_trace_text()
    result = compress_for_lg(raw, "tiny", dry_run=True, preliminary=True)
''',
          )
      dest_lg.joinpath(name).write_text(text, encoding="utf-8")

  shutil.copytree(ROOT / "tests" / "fixtures" / "lg", RELEASE / "tests" / "fixtures" / "lg", dirs_exist_ok=True)
  shutil.copytree(ROOT / "tests" / "golden" / "lg", RELEASE / "tests" / "golden" / "lg", dirs_exist_ok=True)

  quality = '''"""Quality smoke: v3 dry-run output matches bundled reference artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from log_guard.lg.pipeline import compress_for_lg

ROOT = Path(__file__).resolve().parents[2]
EVAL_RAW = ROOT / "tests" / "fixtures" / "eval_raw"
EXPECTED = ROOT / "tests" / "fixtures" / "expected"

STAGE_FILES = [
    "01_soft_clean.txt",
    "02_temporal.txt",
    "03_stacktrace.txt",
    "04_value_extract.txt",
    "05_mid_clean.txt",
    "03b_inplace_sanitize.txt",
    "06_ghost_timeline.txt",
    "07_compressed_payload.txt",
    "08_post_assembly.txt",
]

CASES = ["10", "linux"]


@pytest.mark.parametrize("eval_id", CASES)
def test_v3_output_matches_reference(eval_id: str, tmp_path, monkeypatch):
    raw_path = EVAL_RAW / f"{eval_id}.txt"
    ref_dir = EXPECTED / eval_id
    if not raw_path.is_file() or not ref_dir.is_dir():
        pytest.skip(f"missing fixtures for {eval_id}")

    monkeypatch.setenv("LOGGUARD_HOME", str(tmp_path))
    result = compress_for_lg(raw_path.read_text(encoding="utf-8"), eval_id, dry_run=True)
    run_inter = tmp_path / eval_id / "intermediate"

    failures: list[str] = []
    for name in STAGE_FILES:
        ref = ref_dir / name
        ours = run_inter / name
        if not ref.is_file():
            continue
        if not ours.is_file():
            failures.append(f"{name}: missing")
            continue
        if ref.read_text(encoding="utf-8") != ours.read_text(encoding="utf-8"):
            failures.append(f"{name}: byte mismatch")

    ref_vals = ref_dir / "extracted_values.json"
    ours_vals = run_inter / "extracted_values.json"
    if ref_vals.is_file() and ours_vals.is_file():
        if json.loads(ref_vals.read_text()) != json.loads(ours_vals.read_text()):
            failures.append("extracted_values.json: mismatch")

    ref_asm = ref_dir / "08_post_assembly.txt"
    if ref_asm.is_file() and result.compressed != ref_asm.read_text(encoding="utf-8"):
        failures.append(
            f"final output: ref={len(ref_asm.read_text())} ours={len(result.compressed)}"
        )

    if failures:
        pytest.fail(f"eval {eval_id}:\\n" + "\\n".join(failures))
'''
  (dest_lg / "test_quality_smoke.py").write_text(quality, encoding="utf-8")


def _copy_cursorrules() -> None:
    for candidate in (PKG / ".cursorrules", ROOT / "releases" / "log-guard" / ".cursorrules"):
        if candidate.is_file():
            rules = candidate.read_text(encoding="utf-8")
            rules = rules.replace("[LG:<id>]", "[LogGuard:<id>]")
            (RELEASE / ".cursorrules").write_text(rules, encoding="utf-8")
            return


def vendor_release(*, clean: bool = True) -> Path:
    if clean and RELEASE.exists():
        _rm_tree(RELEASE)
    RELEASE.mkdir(parents=True, exist_ok=True)

    _copy_production_core()
    _copy_preprocess()
    _copy_lg()
    _copy_tests()
    _bundle_quality_fixtures()
    _write_pyproject()
    _write_readme()
    _write_env_example()
    _write_conftest()
    _copy_cursorrules()
    shutil.copy2(ROOT / "LICENSE", RELEASE / "LICENSE")
    shutil.copy2(PKG / "gitignore", RELEASE / ".gitignore")

    return RELEASE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-clean", action="store_true")
    args = parser.parse_args()
    dest = vendor_release(clean=not args.no_clean)
    print(f"Built production release at {dest}")


if __name__ == "__main__":
    main()
