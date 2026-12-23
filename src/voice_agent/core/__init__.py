"""Core voice agent pipeline, turn-taking, and lifecycle modules."""

from voice_agent.core.lifecycle import register_lifecycle_handlers
from voice_agent.core.pipeline import VoiceAgentBundle, build_pipeline, create_voice_agent
from voice_agent.core.turns import (
    build_context_aggregator_pair,
    build_turn_strategies,
    build_vad_analyzer,
)

__all__ = [
    "VoiceAgentBundle",
    "build_context_aggregator_pair",
    "build_pipeline",
    "build_turn_strategies",
    "build_vad_analyzer",
    "create_voice_agent",
    "register_lifecycle_handlers",
]
