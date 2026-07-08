"""Harbor agent: Gemini bash loop with passive Log Guard stdout interception."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, override

from google import genai
from google.genai import types
from loguru import logger

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from log_guard.terminal_bench.compress import compress_terminal_stdout
from log_guard.terminal_bench.constants import ARCH_BASELINE, ARCH_V23
from log_guard.terminal_bench.distill import get_rotating_client
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from log_guard.terminal_bench.models import TrajectoryStep
from log_guard.terminal_bench.trajectory import append_trajectory_step

_THOUGHT_RE = re.compile(r"<thought>.*?</thought>\s*", re.DOTALL | re.IGNORECASE)

_SYSTEM = """You are a terminal agent. Complete the task using bash commands.
Call execute_bash_command for each command. When finished, reply with a brief summary."""


def _strip_thoughts(text: str) -> str:
    return _THOUGHT_RE.sub("", text).strip()


def _resolve_model(model_name: str | None) -> str:
    if not model_name:
        return "gemini-3.1-flash-lite"
    if "/" in model_name:
        return model_name.split("/", maxsplit=1)[1]
    return model_name


class LogGuardGeminiAgent(BaseAgent):
    """Gemini agent with optional v23 passive stdout compression."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        architecture: str = ARCH_V23,
        max_iterations: int = 15,
        preliminary: bool = True,
        compress_dry_run: bool = False,
        parser_model: str | None = None,
        **kwargs: Any,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self._architecture = architecture
        self._max_iterations = max_iterations
        self._preliminary = preliminary
        self._compress_dry_run = compress_dry_run
        self._model = _resolve_model(model_name)
        self._parser_model = _resolve_model(parser_model) if parser_model else None
        self._trajectory_path = logs_dir / "trajectory.jsonl"
        self._checkpoint_path = logs_dir / "checkpoint.json"
        self._step = 0
        self._total_in = 0
        self._total_out = 0

    @staticmethod
    @override
    def name() -> str:
        return "log_guard_gemini"

    @override
    def version(self) -> str | None:
        return "0.1.0"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        self._trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        if self._trajectory_path.exists():
            self._trajectory_path.unlink()
        logger.info(
            "LogGuardGeminiAgent setup arch={} executor_model={} parser_model={} logs={}",
            self._architecture,
            self._model,
            self._parser_model or "(default)",
            self.logs_dir,
        )

    def _write_checkpoint(self, *, status: str, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "status": status,
            "step": self._step,
            "architecture": self._architecture,
            "model": self._model,
            "parser_model": self._parser_model,
            "total_input_tokens": self._total_in,
            "total_output_tokens": self._total_out,
            **(extra or {}),
        }
        self._checkpoint_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _tools(self) -> list[types.Tool]:
        decl = types.FunctionDeclaration(
            name="execute_bash_command",
            description="Run one bash command in the sandbox and return stdout/stderr.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                },
                "required": ["command"],
            },
        )
        return [types.Tool(function_declarations=[decl])]

    async def _compress(self, raw: str) -> tuple[str, str, bool, float]:
        if self._architecture == ARCH_BASELINE:
            return raw, "passthrough", False, 0.0
        result = compress_terminal_stdout(
            raw,
            ARCH_V23,
            parser_model=self._parser_model,
            preliminary=self._preliminary,
            dry_run=self._compress_dry_run,
        )
        return result.compressed, result.route, result.distill_called, result.latency_ms

    async def _run_bash(
        self,
        environment: BaseEnvironment,
        command: str,
    ) -> TrajectoryStep:
        self._step += 1
        t0 = time.perf_counter()
        exec_result = await environment.exec(command, timeout_sec=600)
        raw_parts = []
        if exec_result.stdout:
            raw_parts.append(exec_result.stdout)
        if exec_result.stderr:
            raw_parts.append(exec_result.stderr)
        if exec_result.return_code != 0:
            raw_parts.append(f"[exit {exec_result.return_code}]")
        raw = "\n".join(raw_parts) if raw_parts else "(no output)"
        cmd_lower = command.strip().lower()
        if any(cmd_lower.startswith(p) for p in ("cat ", "head ", "tail ", "grep ", "sed ", "awk ")):
            # Benchmark artifact bypass: native agents use read_file GUI tools, not terminal cat.
            # Do not punish the agent by distilling source code.
            compressed, route, distill_called, compress_ms = raw, "passthrough", False, 0.0
        else:
            compressed, route, distill_called, compress_ms = await self._compress(raw)
        step = TrajectoryStep(
            step=self._step,
            command=command,
            raw_stdout=raw,
            compressed_stdout=compressed,
            compression_route=route,
            distill_called=distill_called,
            compression_latency_ms=compress_ms,
            architecture=self._architecture,
        )
        append_trajectory_step(self._trajectory_path, step)
        self._write_checkpoint(
            status="running",
            extra={"last_command": command, "elapsed_ms": (time.perf_counter() - t0) * 1000},
        )
        logger.info(
            "step {} exit={} route={} raw={} comp={}",
            self._step,
            exec_result.return_code,
            route,
            len(raw),
            len(compressed),
        )
        return step

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        client, _ = get_rotating_client()
        config = types.GenerateContentConfig(
            system_instruction=_SYSTEM,
            tools=self._tools(),
            temperature=0.2,
            thinking_config=types.ThinkingConfig(thinking_level="high"),
        )
        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part(text=instruction)]),
        ]
        self._write_checkpoint(status="started", extra={"instruction_chars": len(instruction)})

        def _is_retryable(exc: BaseException) -> bool:
            msg = str(exc)
            # 429 quota, 500/503 transient backend errors (common under concurrent gemma load).
            return any(code in msg for code in ("429", "500", "503"))

        @retry(
            retry=retry_if_exception(_is_retryable),
            stop=stop_after_attempt(10),
            wait=wait_exponential(multiplier=2, min=4, max=30),
            reraise=True,
        )
        def _generate():
            return client.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )

        try:
            for iteration in range(1, self._max_iterations + 1):
                response = _generate()
                usage = response.usage_metadata
                if usage:
                    self._total_in += int(usage.prompt_token_count or 0)
                    self._total_out += int(usage.candidates_token_count or 0)

                parts = response.candidates[0].content.parts if response.candidates else []
                function_calls = [p for p in parts if p.function_call]

                if not function_calls:
                    text = _strip_thoughts(response.text or "")
                    self._write_checkpoint(status="completed", extra={"final_text": text[:500]})
                    break

                # Preserve full model parts (incl. thought_signature) for thinking+tools.
                contents.append(response.candidates[0].content)

                response_parts: list[types.Part] = []
                for part in function_calls:
                    fc = part.function_call
                    if not fc or fc.name != "execute_bash_command":
                        continue
                    args = dict(fc.args or {})
                    command = str(args.get("command", "")).strip()
                    if not command:
                        continue
                    step = await self._run_bash(environment, command)
                    response_parts.append(
                        types.Part(
                            function_response=types.FunctionResponse(
                                name="execute_bash_command",
                                response={"output": step.compressed_stdout},
                            )
                        )
                    )

                if not response_parts:
                    break

                contents.append(types.Content(role="user", parts=response_parts))
                self._write_checkpoint(status="running", extra={"iteration": iteration})
        finally:
            context.n_input_tokens = self._total_in
            context.n_output_tokens = self._total_out
            context.metadata = {
                "architecture": self._architecture,
                "steps": self._step,
                "trajectory_path": str(self._trajectory_path),
                "executor_model": self._model,
                "parser_model": self._parser_model,
            }
