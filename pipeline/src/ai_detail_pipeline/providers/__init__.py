"""Adapters that isolate model/runtime specifics from the public pipeline."""

from .registry import ProviderRegistry

__all__ = ["ProviderRegistry"]

