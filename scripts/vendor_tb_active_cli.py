#!/usr/bin/env python3
"""Build offline linux vendor bundle for TB active-cli mode (no PyPI in containers)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "releases" / "log-guard-v1.0.0"
DIST = ROOT / "dist" / "tb-active-cli"
VENDOR = DIST / "vendor" / "linux"


def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd or ROOT, check=True)


def main() -> None:
    VENDOR.mkdir(parents=True, exist_ok=True)
    req = DIST / "vendor" / "requirements.txt"
    req.parent.mkdir(parents=True, exist_ok=True)

    _run(["uv", "build", "--out-dir", str(DIST)], cwd=RELEASE)
    _run(["uv", "pip", "compile", "pyproject.toml", "-o", str(req)], cwd=RELEASE)

    wheel = next(DIST.glob("log_guard-*.whl"))

    # Heavy linux binaries (cp313)
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "numpy==2.5.1",
            "scipy==1.18.0",
            "scikit-learn==1.9.0",
            "-d",
            str(VENDOR),
            "--platform",
            "manylinux_2_28_x86_64",
            "--python-version",
            "3.13",
            "--only-binary=:all:",
        ],
    )
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "cffi==2.1.0",
            "cryptography==49.0.0",
            "charset-normalizer==3.4.9",
            "pydantic-core==2.46.4",
            "websockets==16.1",
            "-d",
            str(VENDOR),
            "--platform",
            "manylinux2014_x86_64",
            "--python-version",
            "3.13",
            "--only-binary=:all:",
        ],
    )
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "drain3==0.9.11",
            "jsonpickle==1.5.1",
            "cachetools==4.2.1",
            "-d",
            str(VENDOR),
        ],
    )
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "annotated-types",
            "anyio",
            "certifi",
            "colorama",
            "distro",
            "google-auth",
            "google-genai",
            "h11",
            "httpcore",
            "httpx",
            "idna",
            "lark",
            "loguru",
            "pydantic",
            "python-dotenv",
            "requests",
            "tenacity",
            "typing-extensions",
            "typing-inspection",
            "urllib3",
            "sniffio",
            "pyasn1",
            "pyasn1-modules",
            "pycparser",
            "joblib",
            "narwhals",
            "threadpoolctl",
            "setuptools",
            "wheel",
            "-d",
            str(VENDOR),
        ],
    )

    import shutil

    shutil.copy2(wheel, VENDOR / wheel.name)
    count = len(list(VENDOR.iterdir()))
    print(f"OK — {count} artifacts in {VENDOR}")


if __name__ == "__main__":
    main()
