"""Core reusable Pipecat pipeline and worker assembly."""

from dataclasses import dataclass
from uuid import uuid4

from pipecat.observers.base_observer import BaseObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMUserAggregator,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.processors.frameworks.langchain import LangchainProcessor
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService
from pipecat.transports.base_transport import BaseTransport

from voice_agent.agents import build_agent_processor
from voice_agent.config import AgentSettings
from voice_agent.core.lifecycle import register_lifecycle_handlers
from voice_agent.core.observability import build_default_observers
from voice_agent.core.turns import build_context_aggregator_pair
from voice_agent.providers.stt import create_stt_service
from voice_agent.providers.tts import create_tts_service
from voice_agent.tools.registry import ToolRegistry


@dataclass
class VoiceAgentBundle:
    """Container holding the wired Pipecat pipeline, worker, and components."""

    pipeline: Pipeline
    worker: PipelineWorker
    context: LLMContext
    user_aggregator: LLMUserAggregator
    assistant_aggregator: LLMAssistantAggregator
    stt: STTService
    llm: FrameProcessor
    tts: TTSService
    session_id: str


def build_pipeline(
    *,
    transport: BaseTransport,
    stt: STTService,
    llm: FrameProcessor,
    tts: TTSService,
    user_aggregator: LLMUserAggregator,
    assistant_aggregator: LLMAssistantAggregator,
    extra_pre_llm_processors: list[FrameProcessor] | None = None,
    extra_post_llm_processors: list[FrameProcessor] | None = None,
) -> Pipeline:
    """Assemble the transport-agnostic real-time voice pipeline."""
    processors: list[FrameProcessor] = [
        transport.input(),
        stt,
        user_aggregator,
        *(extra_pre_llm_processors or []),
        llm,
        *(extra_post_llm_processors or []),
        tts,
        transport.output(),
        assistant_aggregator,
    ]
    return Pipeline(processors)


def create_voice_agent(
    *,
    transport: BaseTransport,
    settings: AgentSettings,
    stt: STTService | None = None,
    llm: FrameProcessor | None = None,
    tts: TTSService | None = None,
    tool_registry: ToolRegistry | None = None,
    observers: list[BaseObserver] | None = None,
    extra_pre_llm_processors: list[FrameProcessor] | None = None,
    extra_post_llm_processors: list[FrameProcessor] | None = None,
    register_lifecycle: bool = True,
    session_id: str | None = None,
) -> VoiceAgentBundle:
    """Build the full voice agent pipeline and ``PipelineWorker`` for a session."""
    resolved_session_id = session_id or uuid4().hex
    resolved_stt = create_stt_service(settings, override=stt)
    resolved_tools = tool_registry.tools if tool_registry else ()
    resolved_llm: FrameProcessor = (
        llm
        if llm is not None
        else build_agent_processor(settings=settings, tools=resolved_tools)
    )
    if isinstance(resolved_llm, LangchainProcessor):
        resolved_llm.set_participant_id(resolved_session_id)
    resolved_tts = create_tts_service(settings, override=tts)

    # Keep the static system prompt out of mutable turn messages so LLM prefix
    # caching stays warm; use LLMContext for conversation turns and tools only.
    tools_schema = tool_registry.build_tools_schema() if tool_registry else None
    context = (
        LLMContext(tools=tools_schema)
        if tools_schema is not None
        else LLMContext()
    )

    aggregator_pair = build_context_aggregator_pair(context, settings)
    user_aggregator = aggregator_pair.user()
    assistant_aggregator = aggregator_pair.assistant()

    pipeline = build_pipeline(
        transport=transport,
        stt=resolved_stt,
        llm=resolved_llm,
        tts=resolved_tts,
        user_aggregator=user_aggregator,
        assistant_aggregator=assistant_aggregator,
        extra_pre_llm_processors=extra_pre_llm_processors,
        extra_post_llm_processors=extra_post_llm_processors,
    )

    resolved_observers = (
        observers if observers is not None else build_default_observers(settings)
    )

    worker = PipelineWorker(
        pipeline,
        enable_rtvi=settings.enable_rtvi,
        enable_turn_tracking=settings.enable_turn_tracking,
        idle_timeout_secs=settings.pipeline_idle_timeout_secs,
        observers=resolved_observers,
        params=PipelineParams(
            audio_in_sample_rate=settings.audio_in_sample_rate,
            audio_out_sample_rate=settings.audio_out_sample_rate,
            enable_metrics=settings.enable_metrics,
            enable_usage_metrics=settings.enable_usage_metrics,
        ),
    )

    if register_lifecycle:
        register_lifecycle_handlers(
            transport=transport,
            worker=worker,
            user_aggregator=user_aggregator,
            settings=settings,
        )

    return VoiceAgentBundle(
        pipeline=pipeline,
        worker=worker,
        context=context,
        user_aggregator=user_aggregator,
        assistant_aggregator=assistant_aggregator,
        stt=resolved_stt,
        llm=resolved_llm,
        tts=resolved_tts,
        session_id=resolved_session_id,
    )
