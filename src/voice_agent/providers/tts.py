"""Pluggable Text-to-Speech (TTS) provider border, Sarvam, and registry."""

from collections.abc import AsyncGenerator
from typing import Any

from pipecat.frames.frames import Frame
from pipecat.services.tts_service import TextAggregationMode, TTSService

from voice_agent.config import AgentSettings
from voice_agent.utils import (
    AudioProviderSpec,
    ClauseTextAggregator,
    ProviderRegistry,
    load_service_class,
    parse_provider_spec,
    resolve_api_key,
)


class CustomTTSService(TTSService):
    """Skeleton TTS service inheriting Pipecat's ``TTSService`` contract."""

    def __init__(self, *, sample_rate: int | None = None, **kwargs) -> None:
        super().__init__(sample_rate=sample_rate, **kwargs)

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Synthesize incoming text into ``TTSAudioRawFrame`` chunks."""
        pass
        if False:
            yield None


_TTS_SPECS: dict[str, AudioProviderSpec] = {
    "sarvam": AudioProviderSpec(
        module_path="pipecat.services.sarvam.tts",
        class_name="SarvamTTSService",
        env_keys=("TTS_API_KEY", "SARVAM_API_KEY"),
        supports_buffer_settings=True,
    ),
    "deepgram": AudioProviderSpec(
        module_path="pipecat.services.deepgram.tts",
        class_name="DeepgramTTSService",
        env_keys=("TTS_API_KEY", "DEEPGRAM_API_KEY"),
        include_language=False,
    ),
    "openai": AudioProviderSpec(
        module_path="pipecat.services.openai.tts",
        class_name="OpenAITTSService",
        env_keys=("TTS_API_KEY", "OPENAI_API_KEY"),
    ),
    "cartesia": AudioProviderSpec(
        module_path="pipecat.services.cartesia.tts",
        class_name="CartesiaTTSService",
        env_keys=("TTS_API_KEY", "CARTESIA_API_KEY"),
    ),
    "elevenlabs": AudioProviderSpec(
        module_path="pipecat.services.elevenlabs.tts",
        class_name="ElevenLabsTTSService",
        env_keys=("TTS_API_KEY", "ELEVENLABS_API_KEY"),
    ),
}

tts_registry: ProviderRegistry[TTSService] = ProviderRegistry("TTS")
tts_registry.register(
    "stub",
    lambda settings: CustomTTSService(sample_rate=settings.audio_out_sample_rate),
)


def _register_tts_spec(provider: str, spec: AudioProviderSpec) -> None:
    def _factory(settings: AgentSettings) -> TTSService:
        service_cls = load_service_class(spec)
        _, model = parse_provider_spec(settings.tts_provider, default_model=settings.tts_model)
        api_key = resolve_api_key(settings.tts_api_key, *spec.env_keys, provider=provider)
        service_settings: dict[str, Any] = {}
        if model:
            service_settings["model"] = model
        if settings.tts_voice:
            service_settings["voice"] = settings.tts_voice
        if spec.include_language and settings.tts_language:
            service_settings["language"] = settings.tts_language
        if spec.supports_buffer_settings:
            if settings.tts_min_buffer_size is not None:
                service_settings["min_buffer_size"] = settings.tts_min_buffer_size
            if settings.tts_max_chunk_length is not None:
                service_settings["max_chunk_length"] = settings.tts_max_chunk_length
        aggregation_mode = (
            TextAggregationMode.TOKEN
            if settings.tts_aggregation_mode == "token"
            else TextAggregationMode.SENTENCE
        )
        service = service_cls(
            api_key=api_key,
            sample_rate=settings.audio_out_sample_rate,
            text_aggregation_mode=aggregation_mode,
            settings=service_cls.Settings(**service_settings),
        )
        if settings.tts_aggregation_mode == "clause":
            service._text_aggregator = ClauseTextAggregator(
                min_chars=settings.tts_clause_min_chars,
                language=settings.tts_language or None,
            )
        return service

    tts_registry.register(provider, _factory)


for _name, _spec in _TTS_SPECS.items():
    _register_tts_spec(_name, _spec)


def create_tts_service(
    settings: AgentSettings,
    *,
    override: TTSService | None = None,
) -> TTSService:
    """Return a TTS service from ``override`` or the configured provider."""
    if override is not None:
        return override
    return tts_registry.create(settings.tts_provider, settings)
