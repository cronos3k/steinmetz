import pytest
from pydantic import ValidationError

from ai_detail_pipeline.contracts import ProviderCapabilities, ProviderExecution, ProviderManifest


def _manifest(*, adapter: str, execution_kind: str, devices: list[str], egress: bool) -> ProviderManifest:
    return ProviderManifest(
        id="provider",
        adapter=adapter,
        version="test",
        capabilities=ProviderCapabilities(
            inputs=["mesh_glb", "prompt"],
            outputs=["mesh_glb"],
            adherence_modes=["direct_mesh"],
        ),
        execution=ProviderExecution(
            kind=execution_kind,
            devices=devices,
            egress=egress,
        ),
    )


def test_http_provider_cannot_bypass_explicit_egress() -> None:
    with pytest.raises(ValidationError, match="egress=true"):
        _manifest(adapter="http", execution_kind="http", devices=["remote"], egress=False)


def test_provider_adapter_must_match_its_execution_kind() -> None:
    with pytest.raises(ValidationError, match="requires execution.kind='http'"):
        _manifest(adapter="http", execution_kind="in_process", devices=["remote"], egress=True)


def test_local_provider_cannot_claim_remote_egress() -> None:
    with pytest.raises(ValidationError, match="only HTTP providers"):
        _manifest(adapter="passthrough", execution_kind="in_process", devices=["cpu"], egress=True)
