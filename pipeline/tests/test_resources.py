from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from ai_detail_pipeline.config import ConfigurationError, load_config
from ai_detail_pipeline.contracts import ProviderCapabilities, ProviderExecution, ProviderManifest
from ai_detail_pipeline.errors import ResourceUnavailable
from ai_detail_pipeline.resources import DeviceInfo, DeviceProbe, ResourceManager


def _cuda_provider(*, min_vram_mb: int = 1) -> ProviderManifest:
    return ProviderManifest(
        id="test-cuda-provider",
        adapter="subprocess",
        version="test",
        capabilities=ProviderCapabilities(
            inputs=["mesh_glb", "prompt"],
            outputs=["mesh_glb"],
            adherence_modes=["direct_mesh"],
        ),
        execution=ProviderExecution(
            kind="isolated_subprocess",
            devices=["cuda:0"],
            exclusive_gpu=True,
            min_vram_mb=min_vram_mb,
        ),
    )


_RECLAIM_URL = "http://127.0.0.1:8190/v1/maintenance/release-gpu"


def test_second_cuda_lease_does_not_probe_until_gpu_gate_is_available(monkeypatch) -> None:
    calls = 0

    def inventory() -> list[DeviceInfo]:
        nonlocal calls
        calls += 1
        return [DeviceInfo("cuda:0", "cuda", "Test GPU", total_vram_mb=24_576, free_vram_mb=24_000)]

    monkeypatch.setattr(DeviceProbe, "inventory", staticmethod(inventory))
    manager = ResourceManager(("cuda:0",), vram_reserve_mb=0)
    provider = _cuda_provider()

    async def exercise() -> None:
        first_entered = asyncio.Event()
        release_first = asyncio.Event()

        async def first() -> None:
            async with manager.lease(provider):
                first_entered.set()
                await release_first.wait()

        async def second() -> None:
            await first_entered.wait()
            async with manager.lease(provider):
                return

        first_task = asyncio.create_task(first())
        await first_entered.wait()
        second_task = asyncio.create_task(second())
        await asyncio.sleep(0.01)
        # The second task is waiting on the GPU gate, so it cannot cache a stale
        # VRAM reading while the first provider still owns the card.
        assert calls == 1
        release_first.set()
        await asyncio.gather(first_task, second_task)
        assert calls == 2
        assert manager.active() is None

    asyncio.run(exercise())


def test_loopback_comfyui_gateway_uses_the_local_cuda_scheduler(monkeypatch) -> None:
    monkeypatch.setattr(
        DeviceProbe,
        "inventory",
        staticmethod(
            lambda: [
                DeviceInfo("cuda:0", "cuda", "Test GPU", total_vram_mb=24_576, free_vram_mb=24_000),
                DeviceInfo("cpu", "cpu", "Test CPU"),
            ]
        ),
    )
    provider = ProviderManifest(
        id="comfy-loopback",
        adapter="comfyui",
        version="test",
        capabilities=ProviderCapabilities(
            inputs=["mesh_glb", "prompt"],
            outputs=["mesh_glb"],
            adherence_modes=["direct_mesh"],
        ),
        execution=ProviderExecution(
            kind="http",
            devices=["cuda:0"],
            exclusive_gpu=True,
            min_vram_mb=1,
        ),
    )

    device = ResourceManager(("cuda:0", "cpu"), vram_reserve_mb=0).select(provider)

    assert device.id == "cuda:0"


def test_insufficient_vram_admission_reclaims_gpu_memory_then_succeeds(monkeypatch) -> None:
    released = False
    probes = 0

    def inventory() -> list[DeviceInfo]:
        nonlocal probes
        probes += 1
        free = 23_000 if released else 17_200
        return [DeviceInfo("cuda:0", "cuda", "Test GPU", total_vram_mb=24_576, free_vram_mb=free)]

    monkeypatch.setattr(DeviceProbe, "inventory", staticmethod(inventory))
    reclaim_requests: list[tuple[str, str]] = []

    def gateway_handler(request: httpx.Request) -> httpx.Response:
        nonlocal released
        reclaim_requests.append((request.method, str(request.url)))
        released = True
        return httpx.Response(
            200, json={"gateway_api": "comfy-detail-gateway/v1", "released": True}, request=request
        )

    manager = ResourceManager(
        ("cuda:0",),
        vram_reserve_mb=1_536,
        gpu_reclaim_url=_RECLAIM_URL,
        reclaim_transport=httpx.MockTransport(gateway_handler),
        reclaim_probe_interval_seconds=0.01,
    )
    provider = _cuda_provider(min_vram_mb=18_432)
    events: list[tuple[str, dict[str, Any]]] = []

    async def exercise() -> None:
        async with manager.lease(
            provider,
            progress_reporter=lambda kind, _message, details: events.append((kind, details)),
        ) as device:
            assert device.id == "cuda:0"
            assert device.free_vram_mb == 23_000

    asyncio.run(exercise())

    assert reclaim_requests == [("POST", _RECLAIM_URL)]
    assert probes == 2  # the failed admission probe plus exactly one re-probe
    assert events == [
        (
            "gpu_reclaim_attempted",
            {
                "provider_id": provider.id,
                "outcome": "released",
                "free_vram_mb_before": 17_200,
                "free_vram_mb_after": 23_000,
            },
        )
    ]


def test_gpu_busy_reclaim_refusal_fails_admission_without_reprobing(monkeypatch) -> None:
    probes = 0

    def inventory() -> list[DeviceInfo]:
        nonlocal probes
        probes += 1
        return [DeviceInfo("cuda:0", "cuda", "Test GPU", total_vram_mb=24_576, free_vram_mb=17_200)]

    monkeypatch.setattr(DeviceProbe, "inventory", staticmethod(inventory))
    reclaim_calls = 0

    def gateway_handler(request: httpx.Request) -> httpx.Response:
        nonlocal reclaim_calls
        reclaim_calls += 1
        return httpx.Response(
            409,
            json={
                "gateway_api": "comfy-detail-gateway/v1",
                "error": {"code": "gpu_busy", "message": "A gateway job is queued or running."},
            },
            request=request,
        )

    manager = ResourceManager(
        ("cuda:0",),
        vram_reserve_mb=1_536,
        gpu_reclaim_url=_RECLAIM_URL,
        reclaim_transport=httpx.MockTransport(gateway_handler),
        reclaim_probe_interval_seconds=0.01,
    )
    provider = _cuda_provider(min_vram_mb=18_432)

    async def exercise() -> None:
        async with manager.lease(provider):
            raise AssertionError("a busy GPU must not be admitted")

    with pytest.raises(ResourceUnavailable) as excinfo:
        asyncio.run(exercise())

    assert reclaim_calls == 1
    assert probes == 1  # gpu_busy means the card is legitimately owned; no re-probe
    details = excinfo.value.details
    assert details["reclaim_attempted"] is True
    assert details["reclaim_outcome"] == "gpu_busy"
    assert details["reclaim_free_vram_mb_before"] == 17_200
    assert details["reclaim_free_vram_mb_after"] is None
    assert excinfo.value.code == "resource_unavailable"


def test_admission_without_configured_reclaim_url_is_unchanged(monkeypatch) -> None:
    monkeypatch.setattr(
        DeviceProbe,
        "inventory",
        staticmethod(
            lambda: [DeviceInfo("cuda:0", "cuda", "Test GPU", total_vram_mb=24_576, free_vram_mb=17_200)]
        ),
    )

    def gateway_handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no reclaim endpoint may be contacted when none is configured")

    manager = ResourceManager(
        ("cuda:0",),
        vram_reserve_mb=1_536,
        reclaim_transport=httpx.MockTransport(gateway_handler),
    )
    provider = _cuda_provider(min_vram_mb=18_432)

    async def exercise() -> None:
        async with manager.lease(provider):
            raise AssertionError("insufficient VRAM must not be admitted")

    with pytest.raises(ResourceUnavailable) as excinfo:
        asyncio.run(exercise())

    assert excinfo.value.code == "resource_unavailable"
    assert "reclaim_attempted" not in excinfo.value.details


def test_non_loopback_reclaim_url_is_rejected_at_startup() -> None:
    with pytest.raises(ValueError, match="loopback"):
        ResourceManager(
            ("cuda:0",),
            vram_reserve_mb=0,
            gpu_reclaim_url="http://192.168.1.50:8190/v1/maintenance/release-gpu",
        )


def _minimal_config_toml(tmp_path: Path) -> Path:
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        "\n".join(
            [
                "[service]",
                f'data_dir = "{(tmp_path / "data").as_posix()}"',
                "",
                "[execution]",
                'gpu_reclaim_url_env = "TEST_MESHDETAIL_GPU_RECLAIM_URL"',
                "",
                "[providers.passthrough]",
                'adapter = "passthrough"',
                'version = "0.1.0"',
                'inputs = ["mesh_glb", "prompt"]',
                'outputs = ["mesh_glb"]',
                'adherence_modes = ["direct_mesh"]',
                'execution_kind = "in_process"',
                'devices = ["cpu"]',
                "",
                "[pipelines.default]",
                'version = "0.1.0"',
                'provider = "passthrough"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    return config_path


def test_config_load_rejects_non_loopback_reclaim_url_from_environment(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = _minimal_config_toml(tmp_path)
    monkeypatch.setenv(
        "TEST_MESHDETAIL_GPU_RECLAIM_URL", "http://192.168.1.50:8190/v1/maintenance/release-gpu"
    )

    with pytest.raises(ConfigurationError, match="loopback"):
        load_config(config_path)


def test_config_load_resolves_loopback_reclaim_url_from_environment(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = _minimal_config_toml(tmp_path)

    monkeypatch.delenv("TEST_MESHDETAIL_GPU_RECLAIM_URL", raising=False)
    disabled = load_config(config_path)
    assert disabled.execution.gpu_reclaim_url_env == "TEST_MESHDETAIL_GPU_RECLAIM_URL"
    assert disabled.execution.gpu_reclaim_url is None

    monkeypatch.setenv("TEST_MESHDETAIL_GPU_RECLAIM_URL", _RECLAIM_URL)
    enabled = load_config(config_path)
    assert enabled.execution.gpu_reclaim_url == _RECLAIM_URL
