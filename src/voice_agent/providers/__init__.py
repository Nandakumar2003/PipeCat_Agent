"""Pluggable STT, TTS, and LiteLLM model providers."""

from voice_agent.providers.llm import create_chat_model
from voice_agent.providers.stt import CustomSTTService, create_stt_service, stt_registry
from voice_agent.providers.tts import CustomTTSService, create_tts_service, tts_registry
from voice_agent.utils import (
    ProviderRegistry,
    parse_provider_spec,
    resolve_api_key,
    unwrap_secret,
)

__all__ = [
    "CustomSTTService",
    "CustomTTSService",
    "ProviderRegistry",
    "create_chat_model",
    "create_stt_service",
    "create_tts_service",
    "parse_provider_spec",
    "resolve_api_key",
    "stt_registry",
    "tts_registry",
    "unwrap_secret",
]
