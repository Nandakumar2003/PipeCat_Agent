"""Central configuration for the Pipecat Voice Agent skeleton."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from voice_agent.prompts.system import DEFAULT_GREETING_PROMPT, DEFAULT_SYSTEM_PROMPT


class AgentSettings(BaseSettings):
    """Typed application settings loaded from environment variables or `.env`.

    Provider/model selections (``STT_PROVIDER``, ``TTS_PROVIDER``, ``LLM_MODEL``)
    must come from the environment instead of hardcoded defaults. Keeping the
    system instruction static preserves provider-side prompt/KV caching.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Agent identity & static prompt
    agent_name: str = "VoiceAgent"
    system_instruction: str = DEFAULT_SYSTEM_PROMPT
    greet_on_connect: bool = True
    greeting_prompt: str = DEFAULT_GREETING_PROMPT

    # Required provider/model configuration (supplied via .env / environment)
    stt_provider: str = Field(..., min_length=1)
    stt_model: str = ""
    stt_language: str = ""
    stt_api_key: SecretStr = SecretStr("")

    tts_provider: str = Field(..., min_length=1)
    tts_model: str = ""
    tts_voice: str = ""
    tts_language: str = ""
    tts_api_key: SecretStr = SecretStr("")

    llm_model: str = Field(..., min_length=1)
    llm_temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    llm_api_key: SecretStr = SecretStr("")
    llm_api_base: str = ""
    llm_max_retries: int = Field(default=1, ge=0, le=3)
    llm_request_timeout: float = Field(default=15.0, gt=0.0)

    # Prompt caching controls (for Anthropic / Bedrock / prefix-cached LLMs)
    enable_prompt_caching: bool = True

    # Audio & transport parameters
    audio_in_sample_rate: int = Field(default=16000, ge=8000)
    audio_out_sample_rate: int = Field(default=24000, ge=8000)

    # VAD & Smart Turn parameters
    vad_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    vad_start_secs: float = Field(default=0.2, ge=0.0)
    vad_stop_secs: float = Field(default=0.2, ge=0.0)
    vad_min_volume: float = Field(default=0.6, ge=0.0, le=1.0)
    enable_smart_turn: bool = True
    smart_turn_cpu_count: int = Field(default=1, ge=1)

    # Barge-in / interruption strategy
    barge_in_mode: Literal["instant", "min_words"] = "instant"
    min_interruption_words: int = Field(default=2, ge=1)
    min_words_use_interim: bool = True
    user_turn_stop_timeout_secs: float = Field(default=3.0, ge=0.5)

    # Idle & lifecycle management
    user_idle_timeout_secs: float = Field(default=8.0, ge=0.0)
    user_idle_reengage_limit: int = Field(default=2, ge=0)
    pipeline_idle_timeout_secs: float | None = Field(default=300.0, ge=10.0)

    # TTS aggregation & streaming chunk controls
    tts_aggregation_mode: Literal["sentence", "clause", "token"] = "sentence"
    tts_clause_min_chars: int = Field(default=20, ge=1)
    tts_min_buffer_size: int | None = Field(default=None, ge=1)
    tts_max_chunk_length: int | None = Field(default=None, ge=1)

    # Observability & RTVI
    enable_metrics: bool = True
    enable_usage_metrics: bool = True
    enable_rtvi: bool = True
    enable_turn_tracking: bool = True
    enable_latency_logging: bool = True
    enable_service_metrics_logging: bool = False

    @field_validator("stt_provider", "tts_provider", "llm_model")
    @classmethod
    def _must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Configuration value must not be blank.")
        return stripped


@lru_cache
def get_settings() -> AgentSettings:
    """Return cached settings instance loaded from environment."""
    return AgentSettings()
