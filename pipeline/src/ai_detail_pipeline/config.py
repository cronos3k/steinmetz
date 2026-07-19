"""Typed configuration loading for the orchestrator (no credentials in files)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import PipelineDefinition, ProviderCapabilities, ProviderExecution, ProviderManifest
from .resources import validate_gpu_reclaim_url


class ConfigurationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ServiceSettings:
    data_dir: Path
    max_upload_mb: int = 256
    cache_enabled: bool = True


@dataclass(frozen=True, slots=True)
class ExecutionSettings:
    device_preference: tuple[str, ...] = ("cuda:0", "cpu")
    vram_reserve_mb: int = 1536
    # Name of the environment variable (endpoint_env pattern) holding the
    # loopback gateway URL used to reclaim warm GPU memory before admission.
    gpu_reclaim_url_env: str | None = None
    # Resolved at config load from the environment; never stored in TOML.
    gpu_reclaim_url: str | None = None


@dataclass(frozen=True, slots=True)
class AppConfig:
    service: ServiceSettings
    execution: ExecutionSettings
    providers: dict[str, ProviderManifest]
    pipelines: dict[str, PipelineDefinition]
    source_path: Path | None = None


def _as_string_list(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ConfigurationError(f"{field_name} must be a non-empty array of strings")
    return value


def _resolve_data_dir(raw: str, config_path: Path | None) -> Path:
    expanded = Path(os.path.expandvars(raw)).expanduser()
    if expanded.is_absolute():
        return expanded
    base = config_path.parent if config_path else Path.cwd()
    return (base / expanded).resolve()


def _provider_from_toml(provider_id: str, values: dict[str, Any]) -> ProviderManifest:
    try:
        adapter = values["adapter"]
        version = values["version"]
        inputs = _as_string_list(values["inputs"], f"providers.{provider_id}.inputs")
        outputs = _as_string_list(values["outputs"], f"providers.{provider_id}.outputs")
        adherence_modes = _as_string_list(
            values["adherence_modes"], f"providers.{provider_id}.adherence_modes"
        )
        devices = _as_string_list(values["devices"], f"providers.{provider_id}.devices")
        execution_kind = values["execution_kind"]
    except KeyError as exc:
        raise ConfigurationError(f"providers.{provider_id} is missing {exc.args[0]}") from exc

    known = {
        "adapter",
        "version",
        "inputs",
        "outputs",
        "adherence_modes",
        "execution_kind",
        "devices",
        "exclusive_gpu",
        "min_vram_mb",
        "unload_strategy",
        "egress",
    }
    settings = {key: value for key, value in values.items() if key not in known}
    try:
        return ProviderManifest(
            id=provider_id,
            adapter=adapter,
            version=version,
            capabilities=ProviderCapabilities(
                inputs=inputs, outputs=outputs, adherence_modes=adherence_modes
            ),
            execution=ProviderExecution(
                kind=execution_kind,
                devices=devices,
                exclusive_gpu=bool(values.get("exclusive_gpu", False)),
                min_vram_mb=int(values.get("min_vram_mb", 0)),
                unload_strategy=values.get(
                    "unload_strategy",
                    "process_exit" if execution_kind == "isolated_subprocess" else "none",
                ),
                egress=bool(values.get("egress", False)),
            ),
            settings=settings,
        )
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"providers.{provider_id} is invalid: {exc}") from exc


def _gpu_reclaim_settings(execution_raw: dict[str, Any]) -> dict[str, str | None]:
    """Resolve the optional GPU-reclaim URL via the endpoint_env indirection.

    The TOML names only an environment variable (matching the providers'
    ``endpoint_env`` convention); the actual URL is supplied by the API
    process environment at service start and must be loopback-only.
    """

    raw_env_name = execution_raw.get("gpu_reclaim_url_env")
    if raw_env_name is None:
        return {"gpu_reclaim_url_env": None, "gpu_reclaim_url": None}
    if not isinstance(raw_env_name, str) or not raw_env_name:
        raise ConfigurationError("execution.gpu_reclaim_url_env must be a non-empty string")
    url = os.environ.get(raw_env_name, "")
    if not url:
        # Reclaim stays disabled until the environment provides the URL.
        return {"gpu_reclaim_url_env": raw_env_name, "gpu_reclaim_url": None}
    try:
        return {"gpu_reclaim_url_env": raw_env_name, "gpu_reclaim_url": validate_gpu_reclaim_url(url)}
    except ValueError as exc:
        raise ConfigurationError(
            f"environment variable {raw_env_name} holds an invalid GPU reclaim URL: {exc}"
        ) from exc


def _pipeline_from_toml(pipeline_id: str, values: dict[str, Any]) -> PipelineDefinition:
    try:
        return PipelineDefinition(
            id=pipeline_id,
            version=str(values["version"]),
            provider_id=str(values["provider"]),
        )
    except KeyError as exc:
        raise ConfigurationError(f"pipelines.{pipeline_id} is missing {exc.args[0]}") from exc


def default_config(data_dir: Path | None = None) -> AppConfig:
    """A safe, dependency-free configuration that proves the full control plane."""

    location = (data_dir or (Path.cwd() / ".meshdetail-data")).resolve()
    passthrough = ProviderManifest(
        id="passthrough",
        adapter="passthrough",
        version="0.1.0",
        capabilities=ProviderCapabilities(
            inputs=["mesh_glb", "prompt"],
            outputs=["mesh_glb"],
            adherence_modes=["direct_mesh"],
        ),
        execution=ProviderExecution(kind="in_process", devices=["cpu"]),
    )
    return AppConfig(
        service=ServiceSettings(data_dir=location),
        execution=ExecutionSettings(),
        providers={passthrough.id: passthrough},
        pipelines={
            "default": PipelineDefinition(
                id="default", version="0.1.0", provider_id=passthrough.id
            )
        },
    )


def load_config(path: str | Path | None = None) -> AppConfig:
    requested = path or os.environ.get("MESHDETAIL_CONFIG")
    if not requested:
        default_path = Path.cwd() / "config.toml"
        if not default_path.exists():
            return default_config()
        config_path = default_path
    else:
        config_path = Path(requested).expanduser().resolve()

    if not config_path.exists():
        raise ConfigurationError(f"configuration file does not exist: {config_path}")
    try:
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigurationError(f"invalid TOML in {config_path}: {exc}") from exc

    service_raw = raw.get("service", {})
    execution_raw = raw.get("execution", {})
    provider_raw = raw.get("providers", {})
    pipeline_raw = raw.get("pipelines", {})
    if not isinstance(provider_raw, dict) or not provider_raw:
        raise ConfigurationError("[providers] must define at least one provider")
    if not isinstance(pipeline_raw, dict) or not pipeline_raw:
        raise ConfigurationError("[pipelines] must define at least one pipeline")

    try:
        service = ServiceSettings(
            data_dir=_resolve_data_dir(str(service_raw.get("data_dir", ".meshdetail-data")), config_path),
            max_upload_mb=int(service_raw.get("max_upload_mb", 256)),
            cache_enabled=bool(service_raw.get("cache_enabled", True)),
        )
        execution = ExecutionSettings(
            device_preference=tuple(
                _as_string_list(
                    execution_raw.get("device_preference", ["cuda:0", "cpu"]),
                    "execution.device_preference",
                )
            ),
            vram_reserve_mb=int(execution_raw.get("vram_reserve_mb", 1536)),
            **_gpu_reclaim_settings(execution_raw),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"invalid service or execution configuration: {exc}") from exc

    if service.max_upload_mb <= 0:
        raise ConfigurationError("service.max_upload_mb must be positive")
    if execution.vram_reserve_mb < 0:
        raise ConfigurationError("execution.vram_reserve_mb cannot be negative")

    providers = {
        provider_id: _provider_from_toml(provider_id, values)
        for provider_id, values in provider_raw.items()
        if isinstance(values, dict)
    }
    if len(providers) != len(provider_raw):
        raise ConfigurationError("each provider must be a TOML table")
    pipelines = {
        pipeline_id: _pipeline_from_toml(pipeline_id, values)
        for pipeline_id, values in pipeline_raw.items()
        if isinstance(values, dict)
    }
    if len(pipelines) != len(pipeline_raw):
        raise ConfigurationError("each pipeline must be a TOML table")

    unknown = {
        pipeline.provider_id
        for pipeline in pipelines.values()
        if pipeline.provider_id not in providers
    }
    if unknown:
        raise ConfigurationError(f"pipelines refer to unknown providers: {', '.join(sorted(unknown))}")

    return AppConfig(
        service=service,
        execution=execution,
        providers=providers,
        pipelines=pipelines,
        source_path=config_path,
    )

