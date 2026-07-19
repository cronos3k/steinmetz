"""Adapter for isolated model environments and reliable GPU memory release on exit."""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import shutil
import subprocess
from pathlib import Path
from time import perf_counter
from typing import Any

from ..contracts import PROVIDER_RESULT_API_VERSION, ProviderInvocation
from ..errors import PipelineError, ProviderUnavailable
from .base import DetailProvider, GeneratedMesh, ProviderRunContext


_SAFE_WORKER_ENV_NAMES = frozenset(
    {
        "APPDATA",
        "CUDA_HOME",
        "CUDA_VISIBLE_DEVICES",
        "HF_HOME",
        "HOME",
        "LANG",
        "LC_ALL",
        "LD_LIBRARY_PATH",
        "LOCALAPPDATA",
        "LOGNAME",
        "MAMBA_ROOT_PREFIX",
        "NVIDIA_DRIVER_CAPABILITIES",
        "NVIDIA_VISIBLE_DEVICES",
        "PATH",
        "PATHEXT",
        "PROGRAMDATA",
        "SHELL",
        "SSL_CERT_FILE",
        "SYSTEMROOT",
        "TEMP",
        "TERM",
        "TMP",
        "TMPDIR",
        "TORCH_HOME",
        "USER",
        "USERPROFILE",
        "WINDIR",
        "WSL_DISTRO_NAME",
        "WSL_INTEROP",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_RUNTIME_DIR",
    }
)


def _worker_environment(configured: dict[str, Any]) -> dict[str, str]:
    """Pass runtime necessities, not the API process's provider credentials."""

    environment = {
        name: value for name in _SAFE_WORKER_ENV_NAMES if (value := os.environ.get(name)) is not None
    }
    environment.update({key: str(value) for key, value in configured.items()})
    return environment


def _worker_spawn_options() -> dict[str, Any]:
    if os.name == "posix":
        # mamba and the actual model Python process stay in this private session.
        return {"start_new_session": True}
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {}


async def _taskkill_tree(process_id: int) -> bool:
    """Best-effort Windows equivalent of a POSIX process-group termination."""

    try:
        killer = await asyncio.create_subprocess_exec(
            "taskkill",
            "/PID",
            str(process_id),
            "/T",
            "/F",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except (FileNotFoundError, OSError):
        return False
    await killer.wait()
    return killer.returncode == 0


async def _terminate_worker_group(process: asyncio.subprocess.Process) -> None:
    """Stop launcher and descendants before the scheduler can release its GPU lease."""

    if process.returncode is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    elif os.name == "nt":
        if not await _taskkill_tree(process.pid) and process.returncode is None:
            process.terminate()
    else:
        process.terminate()

    try:
        await asyncio.wait_for(process.wait(), timeout=10)
        return
    except TimeoutError:
        pass

    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
    elif os.name == "nt":
        await _taskkill_tree(process.pid)
    elif process.returncode is None:
        process.kill()
    await process.wait()


class SubprocessProvider(DetailProvider):
    async def generate(
        self, invocation: ProviderInvocation, context: ProviderRunContext
    ) -> GeneratedMesh:
        command = self.manifest.settings.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(part, str) for part in command):
            raise ProviderUnavailable(
                f"Provider '{self.manifest.id}' has no valid worker command.",
                {"provider_id": self.manifest.id},
            )

        context.work_dir.mkdir(parents=True, exist_ok=True)
        source_path = context.work_dir / "source.glb"
        shutil.copyfile(context.artifacts.path_for(invocation.source_mesh.id), source_path)
        invocation_path = context.work_dir / "invocation.json"
        result_path = context.work_dir / "result.json"
        payload: dict[str, Any] = invocation.model_dump(mode="json")
        payload["worker_contract_api"] = "detail-provider-worker/v1"
        payload["artifact_paths"] = {
            "source_mesh": str(source_path),
            "condition_manifest": str(context.artifacts.path_for(invocation.condition_manifest.id)),
        }
        payload["device"] = context.device.as_dict()
        invocation_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

        configured_environment = self.manifest.settings.get("environment", {})
        if not isinstance(configured_environment, dict) or not all(
            isinstance(key, str)
            and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
            and isinstance(value, (str, int, float))
            for key, value in configured_environment.items()
        ):
            raise ProviderUnavailable(
                f"Provider '{self.manifest.id}' has an invalid environment mapping.",
                {"provider_id": self.manifest.id},
            )
        worker_environment = _worker_environment(configured_environment)
        timeout_seconds = int(self.manifest.settings.get("timeout_seconds", 7200))
        start = perf_counter()
        process = await asyncio.create_subprocess_exec(
            *command,
            "--invocation",
            str(invocation_path),
            "--result",
            str(result_path),
            cwd=str(context.work_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=worker_environment,
            **_worker_spawn_options(),
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout_seconds)
        except asyncio.CancelledError:
            await _terminate_worker_group(process)
            raise
        except TimeoutError as exc:
            await _terminate_worker_group(process)
            raise PipelineError(
                "provider_timeout",
                f"Provider '{self.manifest.id}' exceeded {timeout_seconds} seconds.",
            ) from exc
        elapsed_ms = round((perf_counter() - start) * 1000)
        if process.returncode != 0:
            raise PipelineError(
                "provider_process_failed",
                f"Provider worker '{self.manifest.id}' exited with code {process.returncode}.",
                {
                    "returncode": process.returncode,
                    "stdout": stdout.decode("utf-8", "replace")[-8_000:],
                    "stderr": stderr.decode("utf-8", "replace")[-8_000:],
                },
            )
        if not result_path.exists():
            raise PipelineError(
                "provider_protocol_error",
                f"Provider '{self.manifest.id}' did not write result.json.",
            )
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result.get("provider_result_api") != PROVIDER_RESULT_API_VERSION:
                raise ValueError("unsupported provider_result_api")
            raw_mesh_path = result["mesh_glb_path"]
            if not isinstance(raw_mesh_path, str):
                raise ValueError("mesh_glb_path must be a string")
            mesh_path = Path(raw_mesh_path)
            if not mesh_path.is_absolute():
                mesh_path = context.work_dir / mesh_path
            mesh_path = mesh_path.resolve()
            if not mesh_path.is_relative_to(context.work_dir.resolve()):
                raise ValueError("mesh_glb_path must stay inside the provider work directory")
            mesh = mesh_path.read_bytes()
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise PipelineError(
                "provider_protocol_error",
                f"Provider '{self.manifest.id}' wrote an invalid result contract: {exc}",
            ) from exc
        timings = dict(result.get("timings_ms", {}))
        timings.setdefault("provider_total", elapsed_ms)
        return GeneratedMesh(
            glb=mesh,
            adherence_mode=str(result.get("adherence_mode", "unconstrained")),
            model_version=str(result.get("model_version", self.manifest.version)),
            timings_ms=timings,
            warnings=list(result.get("warnings", [])),
            metadata=dict(result.get("metadata", {})),
        )
