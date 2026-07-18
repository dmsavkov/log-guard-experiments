"""Harbor agent: Gemini bash loop with passive or active-cli Log Guard integration."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any, override

from google import genai
from google.genai import types
from loguru import logger
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from log_guard.terminal_bench.active_cli import (
    COMPRESSION_MODE_ACTIVE_CLI,
    COMPRESSION_MODE_PASSIVE,
    LOGGUARD_HOME_CONTAINER,
    build_active_cli_user_message,
    build_release_wheel,
    harvest_container_logguard_home,
    is_lg_invocation,
    load_cursorrules_for_tb,
    parse_logguard_run_id,
    setup_active_cli_in_container,
)
from log_guard.terminal_bench.compress import compress_terminal_stdout
from log_guard.terminal_bench.constants import ARCH_BASELINE, ARCH_V23, ARCH_V23_ACTIVE_CLI
from log_guard.terminal_bench.distill import get_rotating_client
from log_guard.terminal_bench.models import TrajectoryStep
from log_guard.terminal_bench.trajectory import append_trajectory_step

_THOUGHT_RE = re.compile(r"<thought>.*?</thought>\s*", re.DOTALL | re.IGNORECASE)

_BASE_SYSTEM = """You are a terminal agent. Complete the task using bash commands.
Call execute_bash_command for each command. When finished, reply with a brief summary."""


def _strip_thoughts(text: str) -> str:
    return _THOUGHT_RE.sub("", text).strip()


def _resolve_model(model_name: str | None) -> str:
    if not model_name:
        return "gemini-3.1-flash-lite"
    if "/" in model_name:
        return model_name.split("/", maxsplit=1)[1]
    return model_name


def _system_prompt(*, compression_mode: str, cursorrules_text: str | None) -> str:
    if compression_mode == COMPRESSION_MODE_ACTIVE_CLI and cursorrules_text:
        return f"{_BASE_SYSTEM}\n\n{cursorrules_text}"
    return _BASE_SYSTEM


class LogGuardGeminiAgent(BaseAgent):
    """Gemini agent with passive v23 intercept or prod-like active-cli lg mode."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        architecture: str = ARCH_V23,
        max_iterations: int = 30,
        preliminary: bool = True,
        compress_dry_run: bool = False,
        parser_model: str | None = None,
        compression_mode: str = COMPRESSION_MODE_PASSIVE,
        force_lg: bool = False,
        **kwargs: Any,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self._architecture = architecture
        self._max_iterations = max_iterations
        self._preliminary = preliminary
        self._compress_dry_run = compress_dry_run
        self._compression_mode = compression_mode
        self._force_lg = force_lg
        self._model = _resolve_model(model_name)
        self._parser_model = _resolve_model(parser_model) if parser_model else None
        self._trajectory_path = logs_dir / "trajectory.jsonl"
        self._checkpoint_path = logs_dir / "checkpoint.json"
        self._logguard_harvest_path = logs_dir / "logguard_home"
        self._cursorrules_text: str | None = None
        self._lg_invocations = 0
        self._step = 0
        self._total_in = 0
        self._total_out = 0

    @staticmethod
    @override
    def name() -> str:
        return "log_guard_gemini"

    @override
    def version(self) -> str | None:
        return "0.2.0"

    @property
    def _active_cli(self) -> bool:
        return self._compression_mode == COMPRESSION_MODE_ACTIVE_CLI

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        self._trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        if self._trajectory_path.exists():
            self._trajectory_path.unlink()

        setup_info: dict[str, Any] = {}
        if self._active_cli:
            wheel = build_release_wheel()
            self._cursorrules_text = load_cursorrules_for_tb()
            setup_info = await setup_active_cli_in_container(
                environment,
                wheel_path=wheel,
                cursorrules_text=self._cursorrules_text,
            )
            await environment.exec(f"mkdir -p {LOGGUARD_HOME_CONTAINER}")

        logger.info(
            "LogGuardGeminiAgent setup arch={} mode={} executor_model={} parser_model={} logs={} setup={}",
            self._architecture,
            self._compression_mode,
            self._model,
            self._parser_model or "(default)",
            self.logs_dir,
            setup_info or None,
        )

    def _write_checkpoint(self, *, status: str, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "status": status,
            "step": self._step,
            "architecture": self._architecture,
            "compression_mode": self._compression_mode,
            "model": self._model,
            "parser_model": self._parser_model,
            "lg_invocations": self._lg_invocations,
            "total_input_tokens": self._total_in,
            "total_output_tokens": self._total_out,
            **(extra or {}),
        }
        self._checkpoint_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _tools(self) -> list[types.Tool]:
        bash_desc = "Run one bash command in the sandbox and return stdout/stderr."
        if self._active_cli:
            bash_desc = (
                "Run one bash command. REQUIRED in active-cli: use `lg run -- <command>` "
                "for every command that produces output (python, git, make, pip, etc.)."
            )
        decl = types.FunctionDeclaration(
            name="execute_bash_command",
            description=bash_desc,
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
        if self._architecture == ARCH_BASELINE or self._active_cli:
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

        lg_invoked = is_lg_invocation(command) if self._active_cli else False
        if lg_invoked:
            self._lg_invocations += 1

        lg_run_id: str | None = None
        lg_raw_chars: int | None = None
        lg_compressed_chars: int | None = None
        route = "passthrough"
        distill_called = False
        compress_ms = 0.0

        if self._active_cli:
            # Agent sees lg's already-compressed stdout. True sizes live in meta.json.
            compressed = raw
            route = "active-cli-raw"
            if lg_invoked:
                lg_run_id = parse_logguard_run_id(raw)
                if lg_run_id:
                    meta = await self._fetch_lg_meta(environment, lg_run_id)
                    if meta:
                        lg_raw_chars = int(meta.get("raw_chars") or 0)
                        lg_compressed_chars = int(meta.get("compressed_chars") or 0)
                        route = str(meta.get("route") or "active-cli")
                        distill_called = bool(meta.get("distill_called"))
                        compress_ms = float(meta.get("latency_ms") or 0.0)
        else:
            cmd_lower = command.strip().lower()
            if any(
                cmd_lower.startswith(p)
                for p in ("cat ", "head ", "tail ", "grep ", "sed ", "awk ")
            ):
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
            compression_mode=self._compression_mode,
            lg_invoked=lg_invoked,
            lg_run_id=lg_run_id,
            lg_raw_chars=lg_raw_chars,
            lg_compressed_chars=lg_compressed_chars,
            raw_chars=lg_raw_chars if lg_raw_chars is not None else len(raw),
            compressed_chars=(
                lg_compressed_chars if lg_compressed_chars is not None else len(compressed)
            ),
        )
        append_trajectory_step(self._trajectory_path, step)
        self._write_checkpoint(
            status="running",
            extra={"last_command": command, "elapsed_ms": (time.perf_counter() - t0) * 1000},
        )
        logger.info(
            "step {} exit={} mode={} lg={} route={} raw={} comp={} lg_raw={} lg_comp={}",
            self._step,
            exec_result.return_code,
            self._compression_mode,
            lg_invoked,
            route,
            len(raw),
            len(compressed),
            lg_raw_chars,
            lg_compressed_chars,
        )
        return step

    async def _fetch_lg_meta(
        self,
        environment: BaseEnvironment,
        run_id: str,
    ) -> dict[str, Any] | None:
        """Read LOGGUARD_HOME/<id>/meta.json from the container after an lg invocation."""
        path = f"{LOGGUARD_HOME_CONTAINER}/{run_id}/meta.json"
        result = await environment.exec(f"cat {path} 2>/dev/null", timeout_sec=30)
        if result.return_code != 0 or not (result.stdout or "").strip():
            return None
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError:
            logger.warning("Invalid lg meta.json for run_id={}", run_id)
            return None

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        client, key_slot = get_rotating_client()
        user_instruction = instruction
        if self._active_cli:
            user_instruction = build_active_cli_user_message(
                instruction,
                force_lg=self._force_lg,
            )
            (self.logs_dir / "active_cli_user_message.txt").write_text(
                user_instruction,
                encoding="utf-8",
            )
            self._write_checkpoint(
                status="instruction_prepared",
                extra={"active_cli_preamble_chars": len(user_instruction) - len(instruction)},
            )

        config = types.GenerateContentConfig(
            system_instruction=_system_prompt(
                compression_mode=self._compression_mode,
                cursorrules_text=self._cursorrules_text,
            ),
            tools=self._tools(),
            temperature=0.2,
            thinking_config=types.ThinkingConfig(thinking_level="high"),
        )
        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part(text=user_instruction)]),
        ]
        self._write_checkpoint(
            status="started",
            extra={
                "instruction_chars": len(instruction),
                "user_message_chars": len(user_instruction),
                "force_lg": self._force_lg,
            },
        )

        def _is_retryable(exc: BaseException) -> bool:
            msg = str(exc).lower()
            return any(
                code in msg
                for code in ("429", "500", "503", "resource_exhausted", "resource exhausted")
            )

        @retry(
            retry=retry_if_exception(_is_retryable),
            stop=stop_after_attempt(20),
            wait=wait_exponential(multiplier=3, min=5, max=120),
            reraise=True,
        )
        def _generate():
            nonlocal client, key_slot
            try:
                return client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                if _is_retryable(exc):
                    key_slot += 1
                    client, key_slot = get_rotating_client(key_index=key_slot)
                    logger.warning(
                        "Executor generate_content retryable error — rotating to key slot {}: {}",
                        key_slot,
                        str(exc)[:200],
                    )
                raise

        try:
            for iteration in range(1, self._max_iterations + 1):
                # Must not block the Harbor asyncio loop (n_concurrent>1 shares one loop).
                response = await asyncio.to_thread(_generate)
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
            if self._active_cli:
                try:
                    await harvest_container_logguard_home(
                        environment,
                        host_dest=self._logguard_harvest_path,
                    )
                except Exception as exc:
                    logger.warning("Failed to harvest container LOGGUARD_HOME: {}", exc)

            lg_rate = round(self._lg_invocations / self._step, 4) if self._step else 0.0
            context.n_input_tokens = self._total_in
            context.n_output_tokens = self._total_out
            context.metadata = {
                "architecture": self._architecture,
                "compression_mode": self._compression_mode,
                "steps": self._step,
                "lg_invocations": self._lg_invocations,
                "lg_invocation_rate": lg_rate,
                "trajectory_path": str(self._trajectory_path),
                "executor_model": self._model,
                "parser_model": self._parser_model,
                "logguard_home_harvest": str(self._logguard_harvest_path),
            }
