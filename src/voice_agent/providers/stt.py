"""Pluggable Speech-to-Text (STT) provider border, Sarvam, and registry."""

from collections.abc import AsyncGenerator
from typing import Any

from pipecat.frames.frames import Frame
from pipecat.services.stt_service import STTService

from voice_agent.config import AgentSettings
from voice_agent.utils import (
    AudioProviderSpec,
    ProviderRegistry,
    load_service_class,
    parse_provider_spec,
    resolve_api_key,
)


class CustomSTTService(STTService):
    """Skeleton STT service inheriting Pipecat's ``STTService`` contract."""

    def __init__(self, *, sample_rate: int | None = None, **kwargs) -> None:
        super().__init__(sample_rate=sample_rate, **kwargs)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Convert incoming PCM audio bytes into ``TranscriptionFrame`` items."""
        pass
        if False:
            yield None


_STT_SPECS: dict[str, AudioProviderSpec] = {
    "sarvam": AudioProviderSpec(
        module_path="pipecat.services.sarvam.stt",
        class_name="SarvamSTTService",
        env_keys=("STT_API_KEY", "SARVAM_API_KEY"),
    ),
    "deepgram": AudioProviderSpec(
        module_path="pipecat.services.deepgram.stt",
        class_name="DeepgramSTTService",
        env_keys=("STT_API_KEY", "DEEPGRAM_API_KEY"),
    ),
    "openai": AudioProviderSpec(
        module_path="pipecat.services.openai.stt",
        class_name="OpenAISTTService",
        env_keys=("STT_API_KEY", "OPENAI_API_KEY"),
    ),
}

stt_registry: ProviderRegistry[STTService] = ProviderRegistry("STT")
stt_registry.register(
    "stub",
    lambda settings: CustomSTTService(sample_rate=settings.audio_in_sample_rate),
)


def _register_stt_spec(provider: str, spec: AudioProviderSpec) -> None:
    def _factory(settings: AgentSettings) -> STTService:
        service_cls = load_service_class(spec)
        _, model = parse_provider_spec(settings.stt_provider, default_model=settings.stt_model)
        api_key = resolve_api_key(settings.stt_api_key, *spec.env_keys, provider=provider)
        service_settings: dict[str, Any] = {}
        if model:
            service_settings["model"] = model
        if spec.include_language and settings.stt_language:
            service_settings["language"] = settings.stt_language
        return service_cls(
            api_key=api_key,
            sample_rate=settings.audio_in_sample_rate,
            settings=service_cls.Settings(**service_settings),
        )

    stt_registry.register(provider, _factory)


for _name, _spec in _STT_SPECS.items():
    _register_stt_spec(_name, _spec)


def create_stt_service(
    settings: AgentSettings,
    *,
    override: STTService | None = None,
) -> STTService:
    """Return an STT service from ``override`` or the configured provider."""
    if override is not None:
        return override
    return stt_registry.create(settings.stt_provider, settings)
