"""Session lifecycle event handlers (connect greeting, idle nudges, disconnect)."""

from loguru import logger
from pipecat.frames.frames import ErrorFrame, LLMMessagesAppendFrame
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.transports.base_transport import BaseTransport

from voice_agent.config import AgentSettings


def register_lifecycle_handlers(
    *,
    transport: BaseTransport,
    worker: PipelineWorker,
    user_aggregator: LLMUserAggregator,
    settings: AgentSettings,
) -> None:
    """Wire transport and aggregator lifecycle hooks onto the active session."""
    idle_nudges = 0

    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport, client) -> None:
        logger.info(f"Client connected: {client}")
        if not settings.greet_on_connect:
            return
        # Append a brief trigger message and run inference so the bot speaks first
        # without mutating the static system prompt (preserving prompt cache prefix).
        await worker.queue_frames(
            [
                LLMMessagesAppendFrame(
                    messages=[{"role": "user", "content": settings.greeting_prompt}],
                    run_llm=True,
                )
            ]
        )

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, client) -> None:
        logger.info(f"Client disconnected: {client}")
        await worker.cancel(reason="client disconnected")

    @worker.event_handler("on_pipeline_error")
    async def on_pipeline_error(_worker, frame: ErrorFrame) -> None:
        processor = frame.processor
        if processor is not None and not processor.is_usable:
            logger.error(f"Unrecoverable pipeline error from {processor.name}: {frame.error}")
            await worker.end(reason=f"unusable processor: {frame.error}")
            return

        source = processor.name if processor is not None else "pipeline"
        logger.warning(f"Recoverable pipeline error from {source}: {frame.error}")

    @user_aggregator.event_handler("on_user_turn_started")
    async def on_user_turn_started(_aggregator, _strategy) -> None:
        nonlocal idle_nudges
        idle_nudges = 0

    @user_aggregator.event_handler("on_user_turn_idle")
    async def on_user_turn_idle(_aggregator) -> None:
        nonlocal idle_nudges
        if settings.user_idle_reengage_limit <= 0:
            return
        idle_nudges += 1
        if idle_nudges > settings.user_idle_reengage_limit:
            logger.info("User idle limit reached; ending conversation gracefully.")
            await worker.end(reason="user idle limit reached")
            return
        logger.debug(f"User idle nudge {idle_nudges}/{settings.user_idle_reengage_limit}")
        await worker.queue_frames(
            [
                LLMMessagesAppendFrame(
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                "[The user has been silent. "
                                "Gently check if they are still there.]"
                            ),
                        }
                    ],
                    run_llm=True,
                )
            ]
        )
