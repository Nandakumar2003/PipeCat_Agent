"""Static system and greeting prompts.

Keeping system prompts static (avoiding per-turn timestamps or dynamic state
inside the system prefix) preserves provider-side KV/prompt caching.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from voice_agent.config import AgentSettings

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, concise, natural-sounding voice AI assistant. "
    "Keep responses conversational and brief for spoken delivery."
)

DEFAULT_GREETING_PROMPT = "Briefly greet the user and ask how you can help today."


def get_system_prompt(settings: "AgentSettings") -> str:
    """Return the active static system prompt from settings or default."""
    return settings.system_instruction or DEFAULT_SYSTEM_PROMPT
