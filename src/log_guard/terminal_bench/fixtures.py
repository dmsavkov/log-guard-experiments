"""Mock command outputs for preliminary / dry-run Terminal-Bench loops."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EVAL_RAW = PROJECT_ROOT / "data" / "eval_1" / "raw"

# Simulated multi-step trajectories per smoke task (command, fixture key).
SMOKE_FIXTURES: dict[str, list[tuple[str, str]]] = {
    "terminal-bench/write-compressor": [
        ("echo 'Hello, world!'", "short"),
    ],
    "write-compressor": [
        ("echo 'Hello, world!'", "short"),
    ],
    "terminal-bench/build-cython-ext": [
        ("python broken.py", "traceback"),
        ("cat broken.py", "short"),
    ],
    "build-cython-ext": [
        ("python broken.py", "traceback"),
        ("cat broken.py", "short"),
    ],
    "terminal-bench/regex-log": [
        ("python etl.py", "warnings"),
        ("head -n 5 output.csv", "short"),
    ],
    "regex-log": [
        ("python etl.py", "warnings"),
        ("head -n 5 output.csv", "short"),
    ],
    # legacy aliases
    "hello-world": [
        ("echo 'Hello, world!'", "short"),
    ],
    "broken-python": [
        ("python broken.py", "traceback"),
        ("cat broken.py", "short"),
    ],
    "pandas-etl": [
        ("python etl.py", "warnings"),
        ("head -n 5 output.csv", "short"),
    ],
}

_FIXTURE_CACHE: dict[str, str] = {}


def _load_fixture(key: str) -> str:
    if key in _FIXTURE_CACHE:
        return _FIXTURE_CACHE[key]
    if key == "short":
        text = "total 4\ndrwxr-xr-x  2 user user 4096 Jan  1 00:00 .\n"
    elif key == "traceback":
        path = EVAL_RAW / "cicd_docker_pytest_synth.txt"
        text = path.read_text(encoding="utf-8")[:8000] if path.is_file() else _fallback_traceback()
    elif key == "warnings":
        path = EVAL_RAW / "pandas_aws_bench_reduced.txt"
        text = path.read_text(encoding="utf-8")[:12000] if path.is_file() else _fallback_warnings()
    else:
        text = f"fixture:{key}\n"
    _FIXTURE_CACHE[key] = text
    return text


def _fallback_traceback() -> str:
    return (
        "Traceback (most recent call last):\n"
        '  File "broken.py", line 3, in <module>\n'
        "    main()\n"
        '  File "broken.py", line 1, in main\n'
        "    raise ValueError('expected int')\n"
        "ValueError: expected int\n"
    )


def _fallback_warnings() -> str:
    return (
        "UserWarning: DataFrame is highly fragmented.\n" * 40
        + "KeyError: 'missing_col'\n"
        + "Traceback (most recent call last):\n"
        "  File \"etl.py\", line 12, in <module>\n"
        "    df['missing_col']\n"
        "KeyError: 'missing_col'\n"
    )


def fixture_stdout(task: str, fixture_key: str) -> str:
    return _load_fixture(fixture_key)


# Generic fixture for tasks without explicit mock data.
_DEFAULT_FIXTURE: list[tuple[str, str]] = [
    ("make build", "traceback"),
    ("cat output.log", "short"),
    ("python run.py", "warnings"),
]


def steps_for_task(task: str) -> list[tuple[str, str]]:
    if task in SMOKE_FIXTURES:
        return list(SMOKE_FIXTURES[task])
    # Graceful fallback: use a generic multi-step fixture so dry-run
    # can exercise the full compression pipeline on any task name.
    return list(_DEFAULT_FIXTURE)
