"""Registry that maps manifests to adapters without leaking model APIs into the core."""

from __future__ import annotations

from ..contracts import ProviderManifest
from ..errors import ProviderUnavailable
from .base import DetailProvider
from .comfyui import ComfyUiProvider
from .http import HttpProvider
from .passthrough import PassthroughProvider
from .subprocess import SubprocessProvider
from .tripo import TripoProvider


class ProviderRegistry:
    def __init__(self, manifests: dict[str, ProviderManifest]) -> None:
        self._manifests = manifests
        self._providers: dict[str, DetailProvider] = {
            provider_id: self._build(manifest) for provider_id, manifest in manifests.items()
        }

    @staticmethod
    def _build(manifest: ProviderManifest) -> DetailProvider:
        if manifest.adapter == "passthrough":
            return PassthroughProvider(manifest)
        if manifest.adapter == "subprocess":
            return SubprocessProvider(manifest)
        if manifest.adapter == "http":
            return HttpProvider(manifest)
        if manifest.adapter == "comfyui":
            return ComfyUiProvider(manifest)
        if manifest.adapter == "tripo":
            return TripoProvider(manifest)
        raise ProviderUnavailable(f"Unsupported adapter '{manifest.adapter}'.")

    def manifest(self, provider_id: str) -> ProviderManifest:
        try:
            return self._manifests[provider_id]
        except KeyError as exc:
            raise ProviderUnavailable(f"Provider '{provider_id}' is not registered.") from exc

    def provider(self, provider_id: str) -> DetailProvider:
        try:
            return self._providers[provider_id]
        except KeyError as exc:
            raise ProviderUnavailable(f"Provider '{provider_id}' is not registered.") from exc

    def manifests(self) -> list[ProviderManifest]:
        return list(self._manifests.values())
