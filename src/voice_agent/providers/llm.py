"""LiteLLM chat model initialization for LangChain agents."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_litellm import ChatLiteLLM

from voice_agent.config import AgentSettings
from voice_agent.utils import unwrap_secret

_EXPLICIT_CACHE_PREFIXES = ("anthropic/", "bedrock/")


def create_chat_model(
    settings: AgentSettings,
    *,
    override: BaseChatModel | None = None,
) -> BaseChatModel:
    """Initialize a streaming LiteLLM chat model from settings.

    Swap providers anytime by changing ``llm_model`` (e.g. ``"openai/gpt-4o-mini"``,
    ``"anthropic/claude-3-5-sonnet-20241022"``, ``"groq/llama-3.3-70b-versatile"``)
    and ``llm_api_key``. Enables system-message prompt caching automatically for
    Anthropic/Bedrock models when ``enable_prompt_caching=True``.
    """
    if override is not None:
        return override

    kwargs: dict[str, Any] = {
        "model": settings.llm_model,
        "temperature": settings.llm_temperature,
        "streaming": True,
        "max_retries": settings.llm_max_retries,
        "request_timeout": settings.llm_request_timeout,
    }
    api_key = unwrap_secret(settings.llm_api_key)
    if api_key:
        kwargs["api_key"] = api_key
    if settings.llm_api_base:
        kwargs["api_base"] = settings.llm_api_base
    if settings.enable_prompt_caching and settings.llm_model.startswith(_EXPLICIT_CACHE_PREFIXES):
        kwargs["model_kwargs"] = {
            "cache_control_injection_points": [{"location": "message", "role": "system"}]
        }

    return ChatLiteLLM(**kwargs)
