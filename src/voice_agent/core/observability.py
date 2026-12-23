"""Default Pipecat latency and service-metrics observers."""

from loguru import logger
from pipecat.observers.base_observer import BaseObserver
from pipecat.observers.service_metrics_observer import (
    ServiceLatencyRecord,
    ServiceMetricsObserver,
    ServiceUsageRecord,
)
from pipecat.observers.user_bot_latency_observer import (
    LatencyBreakdown,
    UserBotLatencyObserver,
)

from voice_agent.config import AgentSettings


def build_default_observers(settings: AgentSettings) -> list[BaseObserver]:
    """Build built-in Pipecat observers according to ``settings``."""
    observers: list[BaseObserver] = []

    if settings.enable_latency_logging:
        latency_observer = UserBotLatencyObserver()

        @latency_observer.event_handler("on_first_bot_speech_latency")
        async def on_first_bot_speech_latency(_observer, latency_seconds: float) -> None:
            logger.info(f"First bot speech latency: {latency_seconds * 1000:.0f} ms")

        @latency_observer.event_handler("on_latency_measured")
        async def on_latency_measured(_observer, latency_seconds: float) -> None:
            logger.info(f"Turn TTFA latency: {latency_seconds * 1000:.0f} ms")

        @latency_observer.event_handler("on_latency_breakdown")
        async def on_latency_breakdown(_observer, breakdown: LatencyBreakdown) -> None:
            lines = breakdown.turn_contribution_lines()
            if lines:
                logger.info("Latency breakdown:\n" + "\n".join(f"  {line}" for line in lines))

        observers.append(latency_observer)

    if settings.enable_service_metrics_logging:
        metrics_observer = ServiceMetricsObserver()

        @metrics_observer.event_handler("on_service_latency")
        async def on_service_latency(_observer, record: ServiceLatencyRecord) -> None:
            logger.info(f"Service latency: {record.model_dump_json(exclude_none=True)}")

        @metrics_observer.event_handler("on_service_usage")
        async def on_service_usage(_observer, record: ServiceUsageRecord) -> None:
            logger.info(f"Service usage: {record.model_dump_json(exclude_none=True)}")

        observers.append(metrics_observer)

    return observers
