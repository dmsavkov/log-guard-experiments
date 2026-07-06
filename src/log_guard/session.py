import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sklearn
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = PROJECT_ROOT / "results"
DEFAULT_TOPIC = "v0.2"
DATA_RAW = PROJECT_ROOT / "data" / "eval_1" / "raw" / "10.txt"
DATA_GOLD = PROJECT_ROOT / "data" / "eval_1" / "gold" / "10.txt"


class ExperimentSession:
    """Timestamped artifact writer for one experiment run."""

    def __init__(self, exp_id: str, config: dict[str, Any]):
        self.exp_id = exp_id
        self.config = config
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        session_run_dir = config.get("session_run_dir")
        if session_run_dir:
            # Multi-eval subruns write directly under parent .../intermediate/eval_{id}/.
            self.run_dir = Path(session_run_dir)
        else:
            topic = config.get("topic", DEFAULT_TOPIC)
            run_base = RESULTS_ROOT / topic / exp_id
            eval_id = config.get("eval_id")
            if eval_id:
                run_base = run_base / str(eval_id)
            self.run_dir = run_base / ts
        self.intermediate_dir = self.run_dir / "intermediate"
        self.intermediate_dir.mkdir(parents=True, exist_ok=True)
        self.metrics: dict[str, Any] = {"phases": {}}
        self._write_json(self.run_dir / "config.json", config)
        self._write_json(
            self.run_dir / "manifest.json",
            {
                "python": sys.version,
                "platform": platform.platform(),
                "sklearn": sklearn.__version__,
                "exp_id": exp_id,
                "timestamp": ts,
            },
        )
        logger.info("Session started: {}", self.run_dir)

    def save_distillation(self, text: str) -> None:
        path = self.run_dir / "distillation.md"
        path.write_text(text, encoding="utf-8")
        logger.info("Saved distillation ({} chars)", len(text))

    def save_intermediate(self, name: str, content: str) -> Path:
        path = self.intermediate_dir / name
        path.write_text(content, encoding="utf-8")
        return path

    def record_phase(self, phase: str, payload: dict[str, Any]) -> None:
        self.metrics["phases"][phase] = payload
        self.flush_metrics()

    def flush_metrics(self) -> None:
        self._write_json(self.run_dir / "metrics.json", self.metrics)

    @staticmethod
    def _write_json(path: Path, data: dict[str, Any]) -> None:
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
