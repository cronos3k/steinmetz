#!/usr/bin/env python3
"""Isolated-worker adapter for the upstream original TRELLIS asset-variant API.

Run this only from the dedicated Linux TRELLIS environment. The orchestration service
launches this process with ``--invocation`` and ``--result``; no core-service import is
needed, which keeps CUDA/custom-operator dependencies out of the control-plane venv.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from typing import Any


RESULT_API = "detail-provider-result/v1"


class _GpuMemorySampler:
    """Sample NVML's CLI view so custom CUDA allocations are not invisible.

    TRELLIS uses several extensions whose allocations are not all represented by
    ``torch.cuda.max_memory_allocated``. The worker owns the process, so a small
    ``nvidia-smi`` sampler is a dependable and dependency-free measurement here.
    Failure to query telemetry must never fail mesh generation.
    """

    def __init__(self, index: int, interval_seconds: float = 0.5) -> None:
        self.index = index
        self.interval_seconds = interval_seconds
        self._stop = Event()
        self._thread: Thread | None = None
        self._samples: list[int] = []

    def _read_used_mb(self) -> int | None:
        try:
            completed = subprocess.run(
                [
                    "nvidia-smi",
                    "--id",
                    str(self.index),
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if completed.returncode != 0:
                return None
            return int(completed.stdout.strip().splitlines()[0].strip())
        except (FileNotFoundError, IndexError, OSError, ValueError, subprocess.SubprocessError):
            return None

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            used_mb = self._read_used_mb()
            if used_mb is not None:
                self._samples.append(used_mb)

    def start(self) -> None:
        used_mb = self._read_used_mb()
        if used_mb is not None:
            self._samples.append(used_mb)
        self._thread = Thread(target=self._run, name="trellis-vram-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, int]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        used_mb = self._read_used_mb()
        if used_mb is not None:
            self._samples.append(used_mb)
        if not self._samples:
            return {}
        return {
            "nvidia_smi_baseline_vram_mb": self._samples[0],
            "nvidia_smi_peak_vram_mb": max(self._samples),
            "nvidia_smi_final_vram_mb": self._samples[-1],
        }


def _cuda_index(invocation: dict[str, Any]) -> int:
    device = invocation.get("device")
    if not isinstance(device, dict):
        return 0
    identifier = device.get("id")
    if not isinstance(identifier, str) or not identifier.startswith("cuda:"):
        return 0
    try:
        return int(identifier.removeprefix("cuda:"))
    except ValueError:
        return 0


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("invocation must be a JSON object")
    return data


def _number_option(options: dict[str, Any], key: str, default: float, minimum: float, maximum: float) -> float:
    value = float(options.get(key, default))
    if not minimum <= value <= maximum:
        raise ValueError(f"provider option '{key}' must be between {minimum} and {maximum}")
    return value


def run(invocation_path: Path, result_path: Path) -> None:
    invocation = _load_json(invocation_path)
    artifact_paths = invocation.get("artifact_paths")
    if not isinstance(artifact_paths, dict) or not isinstance(artifact_paths.get("source_mesh"), str):
        raise ValueError("invocation does not contain artifact_paths.source_mesh")
    source_path = Path(artifact_paths["source_mesh"])
    if not source_path.is_file():
        raise FileNotFoundError(f"source GLB not found: {source_path}")
    prompt = invocation.get("prompt")
    seed = invocation.get("seed")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("invocation prompt must be a non-empty string")
    if not isinstance(seed, int):
        raise ValueError("orchestrator must provide a concrete integer seed")
    options = invocation.get("provider_options")
    if not isinstance(options, dict):
        raise ValueError("provider_options must be an object")
    allowed_options = {"simplify", "texture_size"}
    unexpected_options = sorted(set(options).difference(allowed_options))
    if unexpected_options:
        raise ValueError(
            "unsupported TRELLIS provider option(s): " + ", ".join(unexpected_options)
        )
    configured_model = os.environ.get("TRELLIS_MODEL")
    if not configured_model:
        raise RuntimeError("TRELLIS_MODEL must name a pinned local model directory")
    model_path = Path(configured_model).expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"TRELLIS_MODEL is not a local model directory: {model_path}")
    try:
        max_texture_size = int(os.environ.get("TRELLIS_MAX_TEXTURE_SIZE", "1024"))
    except ValueError as exc:
        raise ValueError("TRELLIS_MAX_TEXTURE_SIZE must be an integer") from exc
    if not 64 <= max_texture_size <= 8192:
        raise ValueError("TRELLIS_MAX_TEXTURE_SIZE must be between 64 and 8192")

    # Imports intentionally happen inside the worker process, after GPU ownership is
    # granted. TRELLIS's custom CUDA stack must never be imported by the API process.
    os.environ.setdefault("SPCONV_ALGO", "native")
    trellis_source = Path(os.environ.get("TRELLIS_SOURCE", "/home/gregor/src/TRELLIS"))
    if not (trellis_source / "trellis").is_dir():
        raise FileNotFoundError(
            "TRELLIS_SOURCE does not contain the TRELLIS checkout; set it in the provider worker environment."
        )
    sys.path.insert(0, str(trellis_source))
    import open3d as o3d
    import torch
    from trellis.pipelines import TrellisTextTo3DPipeline
    from trellis.utils import postprocessing_utils

    if not torch.cuda.is_available():
        raise RuntimeError("TRELLIS variant worker requires CUDA")
    cuda_index = _cuda_index(invocation)
    if cuda_index < 0 or cuda_index >= torch.cuda.device_count():
        raise RuntimeError(f"assigned CUDA device cuda:{cuda_index} is unavailable")
    torch.cuda.set_device(cuda_index)
    torch.cuda.reset_peak_memory_stats(cuda_index)
    simplify = _number_option(options, "simplify", 0.95, 0.0, 1.0)
    texture_size = int(_number_option(options, "texture_size", 1024, 64, max_texture_size))

    sampler = _GpuMemorySampler(cuda_index)
    sampler.start()
    start = perf_counter()
    try:
        mesh = o3d.io.read_triangle_mesh(str(source_path), enable_post_processing=True)
        if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
            raise ValueError("Open3D could not load a non-empty triangle mesh from the GLB")
        pipeline = TrellisTextTo3DPipeline.from_pretrained(str(model_path))
        pipeline.cuda()
        outputs = pipeline.run_variant(
            mesh,
            prompt,
            seed=seed,
            formats=["mesh", "gaussian"],
        )
        if not outputs.get("mesh") or not outputs.get("gaussian"):
            raise RuntimeError("TRELLIS did not return both mesh and Gaussian outputs required for GLB export")
        glb = postprocessing_utils.to_glb(
            outputs["gaussian"][0],
            outputs["mesh"][0],
            simplify=simplify,
            texture_size=texture_size,
        )
        result_path.parent.mkdir(parents=True, exist_ok=True)
        output_path = result_path.parent / "detailed.glb"
        glb.export(str(output_path))
    finally:
        nvidia_memory = sampler.stop()
    elapsed_ms = round((perf_counter() - start) * 1000)
    torch_peak_mb = round(torch.cuda.max_memory_allocated(cuda_index) / (1024 * 1024))
    measured_peak_mb = nvidia_memory.get("nvidia_smi_peak_vram_mb", torch_peak_mb)
    payload = {
        "provider_result_api": RESULT_API,
        "mesh_glb_path": output_path.name,
        "adherence_mode": "direct_mesh",
        "model_version": str(model_path),
        "timings_ms": {"trellis_variant": elapsed_ms},
        "warnings": [
            "TRELLIS variant voxelizes the source at 64^3; geometric adherence must be benchmarked per asset class."
        ],
        "metadata": {
            "checkpoint": str(model_path),
            "seed": seed,
            "peak_vram_mb": measured_peak_mb,
            "torch_peak_vram_mb": torch_peak_mb,
            "simplify": simplify,
            "texture_size": texture_size,
            **nvidia_memory,
        },
    }
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="TRELLIS asset-variant provider worker")
    parser.add_argument("--invocation", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    arguments = parser.parse_args()
    run(arguments.invocation.resolve(), arguments.result.resolve())


if __name__ == "__main__":
    main()
