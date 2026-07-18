"""Prod-like active-cli mode: install release wheel + .cursorrules in TB containers."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

from loguru import logger

from harbor.environments.base import BaseEnvironment

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RELEASE_DIR = PROJECT_ROOT / "releases" / "log-guard-v1.0.0"
CURSORRULES_PATH = RELEASE_DIR / ".cursorrules"
WHEEL_CACHE_DIR = PROJECT_ROOT / "dist" / "tb-active-cli"
VENDOR_LINUX_DIR = WHEEL_CACHE_DIR / "vendor" / "linux"

LOGGUARD_HOME_CONTAINER = "/logs/agent/logguard"
CONTAINER_SETUP_DIR = "/tmp/logguard-setup"
UV_BIN_CONTAINER = "/tmp/uv/bin/uv"
UV_LINUX_CACHE = WHEEL_CACHE_DIR / "uv-linux"
# Pinned linux uv for offline container upload (host downloads once, re-used).
UV_LINUX_RELEASE_URL = (
    "https://github.com/astral-sh/uv/releases/download/0.7.13/uv-x86_64-unknown-linux-gnu.tar.gz"
)

PYTHON_CANDIDATES: tuple[str, ...] = (
    "python3",
    "python",
    "python3.13",
    "python3.12",
    "python3.11",
    "/usr/bin/python3",
    "/usr/local/bin/python3",
)

COMPRESSION_MODE_PASSIVE = "passive"
COMPRESSION_MODE_ACTIVE_CLI = "active-cli"

_LG_INVOCATION_RE = re.compile(
    r"(?:^|\s)(?:uv\s+run\s+)?lg\s+(?:run|read|raw|get|history)\b",
    re.IGNORECASE,
)
_LG_RUN_ID_RE = re.compile(r"\[LogGuard:([0-9a-fA-F]+)\]")


# TB overlay: lg/uv are on PATH after setup; prefer direct `lg run --` over `uv run lg run`.
TB_ACTIVE_CLI_OVERLAY = """
### Terminal-Bench container (verified at agent setup)
- `lg` is on PATH (`/usr/local/bin/lg`).
- `uv` is on PATH (`/usr/local/bin/uv`).
- **Required**: wrap every command that produces stdout/stderr with `lg run -- <command>`.
- Examples: `lg run -- python script.py`, `lg run -- git status`, `lg run -- make build`.
- Do **not** run python/git/make/pip directly without `lg run --`.
- Equivalent form: `uv run lg run -- <command>` also works.
"""


def load_cursorrules() -> str:
    """Single source of truth for in-container rules and system-prompt injection."""
    if not CURSORRULES_PATH.is_file():
        raise FileNotFoundError(f"Release cursorrules missing: {CURSORRULES_PATH}")
    return CURSORRULES_PATH.read_text(encoding="utf-8")


def load_cursorrules_for_tb() -> str:
    """Release rules + TB container overlay (one source, appended once)."""
    return load_cursorrules().rstrip() + "\n\n" + TB_ACTIVE_CLI_OVERLAY.strip() + "\n"


def build_active_cli_user_message(instruction: str, *, force_lg: bool = False) -> str:
    """Prepend mandatory lg usage to the Harbor task instruction (same chat turn)."""
    header = [
        "=== LogGuard active-cli (MANDATORY) ===",
        "The `lg` CLI is installed and verified in this container.",
        "Wrap EVERY command that prints output using: lg run -- <command>",
        "Examples:",
        "  lg run -- python script.py",
        "  lg run -- git clone https://example.com/repo.git /tmp/repo",
        "  lg run -- make build",
        "Do NOT run python/git/make/pip directly without `lg run --`.",
        "Full rules: read .cursorrules in the working directory.",
    ]
    if force_lg:
        header.extend(
            [
                "",
                "STRESS MODE: You MUST use `lg run --` for 100% of commands with output.",
                "Commands without `lg run --` are protocol violations.",
            ]
        )
    header.extend(["", "=== Task ===", instruction.strip()])
    return "\n".join(header)


_RELEASE_PKG = PROJECT_ROOT / "scripts" / "release_pkg" / "src" / "log_guard"
_RELEASE_SRC = RELEASE_DIR / "src" / "log_guard"


def _sync_release_package() -> None:
    """Sync standalone production sources into releases/log-guard-v1.0.0 before wheel build."""
    rel_paths = (
        "lg/pipeline.py",
        "distill.py",
        "prompt.py",
        "pipeline/__init__.py",
        "pipeline/assembly.py",
        "pipeline/config.py",
        "pipeline/passthrough.py",
        "pipeline/snapshots.py",
        "pipeline/stages.py",
        "pipeline/v23_runner.py",
    )
    for rel in rel_paths:
        src = _RELEASE_PKG / rel
        dest = _RELEASE_SRC / rel
        if not src.is_file():
            raise FileNotFoundError(f"Release pkg file missing: {src}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)


def build_release_wheel(*, force: bool = False) -> Path:
    """Build log-guard v1.0.0 wheel from releases/log-guard-v1.0.0."""
    _sync_release_package()
    WHEEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(WHEEL_CACHE_DIR.glob("log_guard-*.whl"), key=lambda p: p.stat().st_mtime)
    if existing and not force:
        return existing[-1]

    logger.info("Building release wheel via uv build in {}", RELEASE_DIR)
    subprocess.run(
        ["uv", "build", "--out-dir", str(WHEEL_CACHE_DIR)],
        cwd=RELEASE_DIR,
        check=True,
    )
    wheels = sorted(WHEEL_CACHE_DIR.glob("log_guard-*.whl"), key=lambda p: p.stat().st_mtime)
    if not wheels:
        raise FileNotFoundError(f"No wheel produced under {WHEEL_CACHE_DIR}")
    wheel = wheels[-1]
    vendor_wheel = VENDOR_LINUX_DIR / wheel.name
    if force or not vendor_wheel.is_file():
        shutil.copy2(wheel, vendor_wheel)
    return wheel


def is_lg_invocation(command: str) -> bool:
    """True when the agent command invokes the lg CLI (not passive intercept)."""
    return bool(_LG_INVOCATION_RE.search(command.strip()))


def parse_logguard_run_id(stdout: str) -> str | None:
    """Extract run id from `[LogGuard:abcd]` header printed by lg."""
    match = _LG_RUN_ID_RE.search(stdout or "")
    return match.group(1) if match else None


def summarize_logguard_home(source_root: Path) -> dict[str, Any]:
    """Aggregate true pipeline compression from LOGGUARD_HOME/<id>/meta.json.

    In active-cli mode the agent only sees already-compressed stdout, so trajectory
    raw_chars==compressed_chars is expected and must NOT be used for compression
    metrics. Meta files store the real pre/post sizes.
    """
    runs: list[dict[str, Any]] = []
    if not source_root.is_dir():
        return {
            "runs": 0,
            "raw_chars_total": 0,
            "compressed_chars_total": 0,
            "compression_ratio": 1.0,
            "step_ratios": [],
            "distill_calls": 0,
            "per_run": [],
        }

    for child in sorted(source_root.iterdir()):
        if not child.is_dir() or child.name in {"runs", "telemetry"}:
            continue
        meta_path = child / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        raw_c = int(meta.get("raw_chars") or 0)
        comp_c = int(meta.get("compressed_chars") or 0)
        ratio = float(meta.get("compression_ratio") or (comp_c / raw_c if raw_c else 1.0))
        runs.append(
            {
                "id": meta.get("id") or child.name,
                "raw_chars": raw_c,
                "compressed_chars": comp_c,
                "compression_ratio": round(ratio, 4),
                "route": meta.get("route"),
                "distill_called": bool(meta.get("distill_called")),
                "cmd": meta.get("cmd"),
            }
        )

    raw_total = sum(r["raw_chars"] for r in runs)
    comp_total = sum(r["compressed_chars"] for r in runs)
    step_ratios = [r["compression_ratio"] for r in runs]
    return {
        "runs": len(runs),
        "raw_chars_total": raw_total,
        "compressed_chars_total": comp_total,
        "compression_ratio": round(comp_total / raw_total, 4) if raw_total else 1.0,
        "step_ratios": step_ratios,
        "distill_calls": sum(1 for r in runs if r["distill_called"]),
        "per_run": runs,
    }


def host_logguard_home() -> Path:
    return Path.home() / ".logguard"


def merge_logguard_tree(
    *,
    source_root: Path,
    host_home: Path | None = None,
    telemetry_mode: str = COMPRESSION_MODE_ACTIVE_CLI,
) -> dict[str, Any]:
    """Merge harvested container LOGGUARD_HOME into host ~/.logguard."""
    dest_root = host_home or host_logguard_home()
    dest_root.mkdir(parents=True, exist_ok=True)

    runs_copied = 0
    telemetry_appended = 0

    if not source_root.is_dir():
        return {"runs_copied": 0, "telemetry_appended": 0, "host_home": str(dest_root)}

    for child in sorted(source_root.iterdir()):
        if child.name == "telemetry.jsonl" and child.is_file():
            telemetry_appended += _append_telemetry(child, dest_root / "telemetry.jsonl", mode=telemetry_mode)
            continue
        if child.is_dir() and (child / "meta.json").is_file():
            target = dest_root / child.name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(child, target)
            runs_copied += 1

    # Legacy runs/ layout
    legacy = source_root / "runs"
    if legacy.is_dir():
        for child in legacy.iterdir():
            if child.is_dir() and (child / "meta.json").is_file():
                target = dest_root / "runs" / child.name
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(child, target)
                runs_copied += 1

    logger.info(
        "Merged LOGGUARD_HOME -> {} (runs={} telemetry_lines={})",
        dest_root,
        runs_copied,
        telemetry_appended,
    )
    return {
        "runs_copied": runs_copied,
        "telemetry_appended": telemetry_appended,
        "host_home": str(dest_root),
    }


def _append_telemetry(source: Path, dest: Path, *, mode: str) -> int:
    if not source.is_file():
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing_keys: set[str] = set()
    if dest.is_file():
        for line in dest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    row = json.loads(line)
                    existing_keys.add(_telemetry_key(row))
                except json.JSONDecodeError:
                    continue

    appended = 0
    with dest.open("a", encoding="utf-8") as fh:
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row["mode"] = mode
            key = _telemetry_key(row)
            if key in existing_keys:
                continue
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            existing_keys.add(key)
            appended += 1
    return appended


def _telemetry_key(row: dict[str, Any]) -> str:
    return "|".join(
        str(row.get(k, ""))
        for k in ("timestamp", "subcommand", "run_id", "cmd", "raw_chars")
    )


async def probe_python_uv(environment: BaseEnvironment) -> dict[str, Any]:
    """Check Python/uv availability inside a TB container."""
    python_bin = await discover_python(environment)
    uv = await environment.exec("command -v uv >/dev/null 2>&1 && uv --version || echo MISSING")
    py_version = ""
    if python_bin:
        py_res = await environment.exec(f"{python_bin} --version 2>&1")
        py_version = (py_res.stdout or py_res.stderr or "").strip()
    return {
        "python_bin": python_bin,
        "python": py_version,
        "uv": (uv.stdout or "").strip(),
        "uv_available": "MISSING" not in (uv.stdout or ""),
    }


async def discover_python(environment: BaseEnvironment) -> str | None:
    """Return first usable python executable inside the container."""
    for candidate in PYTHON_CANDIDATES:
        quoted = candidate if candidate.startswith("/") else candidate
        result = await environment.exec(
            f"command -v {quoted} >/dev/null 2>&1 && {quoted} --version >/dev/null 2>&1 && echo {quoted}"
        )
        if result.return_code == 0 and (result.stdout or "").strip():
            return (result.stdout or "").strip().splitlines()[-1]
    return None


def ensure_linux_uv_binary() -> Path:
    """Download/cache linux x86_64 uv on the host for upload into TB containers."""
    UV_LINUX_CACHE.mkdir(parents=True, exist_ok=True)
    uv_bin = UV_LINUX_CACHE / "uv"
    if uv_bin.is_file():
        return uv_bin

    archive = UV_LINUX_CACHE / "uv-linux.tar.gz"
    logger.info("Downloading linux uv binary from {}", UV_LINUX_RELEASE_URL)
    urllib.request.urlretrieve(UV_LINUX_RELEASE_URL, archive)
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if member.name.endswith("/uv") or member.name == "uv":
                member.name = "uv"
                tf.extract(member, path=UV_LINUX_CACHE, filter="data")
                break
    if not uv_bin.is_file():
        raise FileNotFoundError(f"uv binary not found in {archive}")
    return uv_bin


async def _upload_linux_uv(environment: BaseEnvironment) -> None:
    host_uv = ensure_linux_uv_binary()
    await environment.exec("mkdir -p /tmp/uv/bin")
    await environment.upload_file(host_uv, UV_BIN_CONTAINER)
    await environment.exec(
        f"chmod +x {UV_BIN_CONTAINER} && ln -sf {UV_BIN_CONTAINER} /usr/local/bin/uv"
    )


def ensure_vendor_linux() -> Path:
    """Offline linux wheelhouse for no-network TB containers."""
    wheel = VENDOR_LINUX_DIR / "log_guard-1.0.0-py3-none-any.whl"
    if not wheel.is_file():
        build_release_wheel()
        raise FileNotFoundError(
            f"Offline vendor bundle missing at {VENDOR_LINUX_DIR}. "
            "Run: uv run python scripts/vendor_tb_active_cli.py"
        )
    if len(list(VENDOR_LINUX_DIR.glob("*"))) < 10:
        raise FileNotFoundError(
            f"Offline vendor bundle incomplete at {VENDOR_LINUX_DIR}. "
            "Run: uv run python scripts/vendor_tb_active_cli.py"
        )
    return VENDOR_LINUX_DIR


async def setup_active_cli_in_container(
    environment: BaseEnvironment,
    *,
    wheel_path: Path | None = None,
    cursorrules_text: str | None = None,
) -> dict[str, Any]:
    """Install release lg wheel, write .cursorrules, prepare LOGGUARD_HOME."""
    wheel = wheel_path or build_release_wheel()
    vendor_dir = ensure_vendor_linux()
    rules = cursorrules_text if cursorrules_text is not None else load_cursorrules_for_tb()
    probe = await probe_python_uv(environment)
    logger.info("Container probe before lg install: {}", probe)
    python_bin = probe.get("python_bin")
    if not python_bin:
        raise RuntimeError(
            "active-cli requires Python in the task image; none found. "
            f"Probe: {probe}. Try a task with python3 (e.g. build-cython-ext)."
        )

    await environment.exec(f"mkdir -p {CONTAINER_SETUP_DIR} {LOGGUARD_HOME_CONTAINER}")
    await environment.upload_dir(vendor_dir, f"{CONTAINER_SETUP_DIR}/vendor")

    if not probe["uv_available"]:
        logger.info("uv missing in container — uploading host-cached linux uv binary")
        await _upload_linux_uv(environment)
        uv_check = await environment.exec(f"{UV_BIN_CONTAINER} --version")
        probe["uv_available"] = uv_check.return_code == 0
        probe["uv"] = (uv_check.stdout or uv_check.stderr or "").strip()

    wheel_remote = f"{CONTAINER_SETUP_DIR}/vendor/{wheel.name}"
    vendor_link = f"{CONTAINER_SETUP_DIR}/vendor"
    venv_dir = f"{CONTAINER_SETUP_DIR}/venv"
    install_python = python_bin
    # PEP 668: Debian/Ubuntu mark /usr as externally managed; uv --system still needs
    # --break-system-packages. Some images also lack pip — fall back to a private venv.
    if probe["uv_available"]:
        install_cmd = (
            f"{UV_BIN_CONTAINER} pip install --system --break-system-packages "
            f"--python {python_bin} --no-index --find-links {vendor_link} {wheel_remote}"
        )
    else:
        install_cmd = (
            f"{python_bin} -m pip install --break-system-packages --no-index "
            f"--find-links {vendor_link} {wheel_remote}"
        )

    install_result = await environment.exec(install_cmd, timeout_sec=300)
    if install_result.return_code != 0 and probe["uv_available"]:
        logger.warning(
            "uv system install failed (rc={}); trying private venv: {}",
            install_result.return_code,
            (install_result.stderr or install_result.stdout or "")[:300],
        )
        venv_cmds = (
            f"{UV_BIN_CONTAINER} venv {venv_dir} --python {python_bin} && "
            f"{UV_BIN_CONTAINER} pip install --python {venv_dir}/bin/python "
            f"--no-index --find-links {vendor_link} {wheel_remote} && "
            f"ln -sf {venv_dir}/bin/lg /usr/local/bin/lg && "
            f"ln -sf {venv_dir}/bin/lg /usr/bin/lg"
        )
        install_result = await environment.exec(venv_cmds, timeout_sec=300)
        if install_result.return_code == 0:
            install_python = f"{venv_dir}/bin/python"
    elif install_result.return_code != 0:
        pip_fallback = (
            f"{python_bin} -m pip install --break-system-packages --no-index "
            f"--find-links {vendor_link} {wheel_remote}"
        )
        logger.warning(
            "install failed (rc={}); retrying with pip: {}",
            install_result.return_code,
            (install_result.stderr or install_result.stdout or "")[:300],
        )
        install_result = await environment.exec(pip_fallback, timeout_sec=300)
    if install_result.return_code != 0:
        raise RuntimeError(
            f"lg wheel install failed (rc={install_result.return_code}): "
            f"{install_result.stderr or install_result.stdout}"
        )

    which_lg = await environment.exec("command -v lg || which lg")
    lg_help = await environment.exec("lg --help 2>&1 | head -n 5")
    lg_import = await environment.exec(
        f"{install_python} -c 'from log_guard.lg.cli import main; print(main)'"
    )
    if which_lg.return_code != 0 or lg_import.return_code != 0:
        raise RuntimeError(
            f"lg not usable after install: path={which_lg.stderr} import={lg_import.stderr or lg_import.stdout}"
        )

    if probe["uv_available"]:
        uv_path = await environment.exec("command -v uv || which uv")
        if uv_path.return_code != 0:
            raise RuntimeError(f"uv not on PATH after install: {uv_path.stderr}")

    pwd = await environment.exec("pwd")
    workdir = (pwd.stdout or "/").strip() or "/"
    rules_path = f"{workdir}/.cursorrules"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".cursorrules", delete=False) as fh:
        fh.write(rules)
        host_rules = Path(fh.name)
    try:
        await environment.upload_file(host_rules, rules_path)
    finally:
        host_rules.unlink(missing_ok=True)

    lg_verify = await verify_lg_in_container(environment)

    return {
        "wheel": str(wheel),
        "vendor_dir": str(vendor_dir),
        "python_bin": install_python,
        "logguard_home": LOGGUARD_HOME_CONTAINER,
        "cursorrules_path": rules_path,
        "lg_path": (which_lg.stdout or "").strip(),
        "lg_help": (lg_help.stdout or "").strip(),
        "probe": probe,
        "lg_verify": lg_verify,
        "install_stdout": (install_result.stdout or "")[:500],
    }


async def verify_lg_in_container(environment: BaseEnvironment) -> dict[str, Any]:
    """Smoke-test lg in the container before the agent loop starts."""
    checks: dict[str, Any] = {}
    cases = (
        ("which_lg", "command -v lg"),
        ("which_uv", "command -v uv"),
        ("lg_help", "lg --help 2>&1 | head -n 2"),
        ("lg_echo", "lg run -- echo lg-smoke-ok"),
        ("lg_python", "lg run -- python3 -c \"print('line1\\nline2')\""),
    )
    for name, cmd in cases:
        result = await environment.exec(cmd, timeout_sec=120)
        stdout = (result.stdout or "").strip()
        stderr = (result.stderr or "").strip()
        checks[name] = {
            "return_code": result.return_code,
            "stdout": stdout[:400],
            "stderr": stderr[:400],
        }
        if result.return_code != 0:
            raise RuntimeError(f"lg setup verification failed at {name!r}: {checks[name]}")
        if name == "lg_echo":
            if "lg-smoke-ok" not in stdout:
                raise RuntimeError(f"lg echo smoke missing output: {stdout!r}")
            if "LogGuard:" not in stdout:
                raise RuntimeError(f"lg echo smoke missing LogGuard header: {stdout!r}")
    logger.info("lg container verification passed: {}", list(checks))
    return checks


async def harvest_container_logguard_home(
    environment: BaseEnvironment,
    *,
    host_dest: Path,
) -> Path | None:
    """Download container LOGGUARD_HOME to host path (while env is still running)."""
    check = await environment.exec(f"test -d {LOGGUARD_HOME_CONTAINER} && echo ok || echo missing")
    if "ok" not in (check.stdout or ""):
        logger.warning("No LOGGUARD_HOME at {} to harvest", LOGGUARD_HOME_CONTAINER)
        return None

    if host_dest.exists():
        shutil.rmtree(host_dest)
    host_dest.mkdir(parents=True, exist_ok=True)
    await environment.download_dir(LOGGUARD_HOME_CONTAINER, host_dest)
    logger.info("Downloaded container LOGGUARD_HOME -> {}", host_dest)
    return host_dest
