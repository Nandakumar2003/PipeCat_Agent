"""Shared provider registry, lazy loader, and secret/spec helper utilities."""

import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import SecretStr

from voice_agent.config import AgentSettings

type ProviderFactory[TService] = Callable[[AgentSettings], TService]


@dataclass(frozen=True)
class AudioProviderSpec:
    """Declarative specification for a Pipecat streaming STT/TTS provider."""

    module_path: str
    class_name: str
    env_keys: tuple[str, ...]
    include_language: bool = True
    supports_buffer_settings: bool = False


def parse_provider_spec(spec: str, default_model: str = "") -> tuple[str, str]:
    """Split a LiteLLM-style ``provider/model`` string into ``(provider, model)``."""
    cleaned = spec.strip()
    if "/" in cleaned:
        provider, model = cleaned.split("/", 1)
        return provider.strip().lower(), model.strip() or default_model
    return cleaned.lower(), default_model


def unwrap_secret(value: SecretStr | str | None) -> str:
    """Extract a stripped plaintext string from a ``SecretStr`` or ``str``."""
    if value is None:
        return ""
    if isinstance(value, SecretStr):
        return value.get_secret_value().strip()
    return value.strip()


def resolve_api_key(
    explicit_key: SecretStr | str | None,
    *env_names: str,
    provider: str,
) -> str:
    """Resolve an API key from explicit config first, then environment variables."""
    resolved = unwrap_secret(explicit_key)
    if resolved:
        return resolved
    for env_name in env_names:
        value = os.getenv(env_name, "").strip()
        if value:
            return value
    expected = ", ".join(env_names) if env_names else "provider API key"
    raise ValueError(f"Missing API key for '{provider}'. Set one of: {expected}.")


def load_service_class(spec: AudioProviderSpec) -> type[Any]:
    """Lazily import the Pipecat service class described by ``spec``."""
    module = importlib.import_module(spec.module_path)
    return getattr(module, spec.class_name)


class ProviderRegistry[TService]:
    """Registry mapping provider names to Pipecat service factories."""

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._factories: dict[str, ProviderFactory[TService]] = {}

    def register(
        self, name: str, factory: ProviderFactory[TService] | None = None
    ) -> (
        Callable[[ProviderFactory[TService]], ProviderFactory[TService]]
        | ProviderFactory[TService]
    ):
        """Register a factory by name (usable directly or as a decorator)."""
        normalized = name.strip().lower()

        def _decorator(fn: ProviderFactory[TService]) -> ProviderFactory[TService]:
            self._factories[normalized] = fn
            return fn

        if factory is not None:
            return _decorator(factory)
        return _decorator

    def create(self, name: str, settings: AgentSettings) -> TService:
        """Instantiate the registered service for ``name`` (supports ``provider/model``)."""
        provider, _ = parse_provider_spec(name)
        factory = self._factories.get(provider)
        if factory is None:
            registered = ", ".join(sorted(self._factories)) or "(none)"
            raise ValueError(
                f"Unknown {self._kind} provider '{name}'. "
                f"Registered providers: {registered}"
            )
        return factory(settings)

    def available(self) -> list[str]:
        """Return sorted names of registered providers."""
        return sorted(self._factories)
