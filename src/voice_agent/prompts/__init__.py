"""Centralized static prompt definitions (prefix-stable for prompt caching)."""

from voice_agent.prompts.system import (
    DEFAULT_GREETING_PROMPT,
    DEFAULT_SYSTEM_PROMPT,
    get_system_prompt,
)

__all__ = [
    "DEFAULT_GREETING_PROMPT",
    "DEFAULT_SYSTEM_PROMPT",
    "get_system_prompt",
]
