"""Unified transport factory for WebRTC (browser) and Telephony (phone calls).

Both transport families expose the exact same ``transport.input()`` and
``transport.output()`` processors to the core pipeline, allowing one shared
conversation workflow across Web and Phone channels.
"""

from collections.abc import Callable

from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

from voice_agent.config import AgentSettings

TELEPHONY_TRANSPORTS = ("twilio", "telnyx", "plivo", "exotel", "websocket")


def _make_transport_params[TParams: TransportParams](
    param_cls: type[TParams],
    settings: AgentSettings,
    audio_in_filter: BaseAudioFilter | None,
) -> TParams:
    return param_cls(
        audio_in_enabled=True,
        audio_out_enabled=True,
        audio_in_sample_rate=settings.audio_in_sample_rate,
        audio_out_sample_rate=settings.audio_out_sample_rate,
        audio_in_filter=audio_in_filter,
    )


def build_transport_params(
    settings: AgentSettings,
    *,
    audio_in_filter: BaseAudioFilter | None = None,
) -> dict[str, Callable[[], TransportParams]]:
    """Build ``create_transport`` parameter factories for Web and Phone channels."""
    params: dict[str, Callable[[], TransportParams]] = {
        "webrtc": lambda: _make_transport_params(TransportParams, settings, audio_in_filter),
    }
    for key in TELEPHONY_TRANSPORTS:
        params[key] = lambda: _make_transport_params(
            FastAPIWebsocketParams, settings, audio_in_filter
        )
    return params


async def create_agent_transport(
    runner_args: RunnerArguments,
    settings: AgentSettings,
    *,
    audio_in_filter: BaseAudioFilter | None = None,
) -> BaseTransport:
    """Create the appropriate Web or Telephony transport from ``runner_args``."""
    transport_params = build_transport_params(settings, audio_in_filter=audio_in_filter)
    return await create_transport(runner_args, transport_params)
