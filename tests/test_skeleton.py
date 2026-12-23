"""Verification tests for the Pipecat Voice Agent skeleton."""

import asyncio
from importlib.metadata import version as package_version

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import RunnableLambda
from langchain_litellm import ChatLiteLLM
from langgraph.graph.state import CompiledStateGraph
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import (
    ErrorFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.observers.service_metrics_observer import ServiceMetricsObserver
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.processors.frameworks.langchain import LangchainProcessor
from pipecat.services.sarvam.stt import SarvamSTTService
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.services.tts_service import TextAggregationMode
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_start import MinWordsUserTurnStartStrategy, VADUserTurnStartStrategy
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pydantic import ValidationError

from voice_agent.agents import (
    StreamingLangchainProcessor,
    build_agent_processor,
    build_single_agent,
)
from voice_agent.config import AgentSettings
from voice_agent.core.observability import build_default_observers
from voice_agent.core.pipeline import create_voice_agent
from voice_agent.core.turns import build_turn_strategies
from voice_agent.prompts import DEFAULT_SYSTEM_PROMPT, get_system_prompt
from voice_agent.providers import (
    CustomSTTService,
    CustomTTSService,
    create_chat_model,
    create_stt_service,
    create_tts_service,
    stt_registry,
    tts_registry,
)
from voice_agent.tools import ToolRegistry
from voice_agent.transports.factory import TELEPHONY_TRANSPORTS, build_transport_params
from voice_agent.utils import ClauseTextAggregator, graph_to_streaming_runnable


def _make_settings(**overrides) -> AgentSettings:
    defaults = {
        "_env_file": None,
        "stt_provider": "stub",
        "tts_provider": "stub",
        "llm_model": "openai/gpt-4o-mini",
    }
    defaults.update(overrides)
    return AgentSettings(**defaults)


class _StubPassThroughProcessor(FrameProcessor):
    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _DummyTransport(BaseTransport):
    def __init__(self) -> None:
        super().__init__(name="dummy")
        self._in = _StubPassThroughProcessor(name="dummy-in")
        self._out = _StubPassThroughProcessor(name="dummy-out")
        self._register_event_handler("on_client_connected")
        self._register_event_handler("on_client_disconnected")

    def input(self) -> FrameProcessor:
        return self._in

    def output(self) -> FrameProcessor:
        return self._out


def test_missing_required_env_settings_raises_validation_error(monkeypatch):
    for key in ("STT_PROVIDER", "TTS_PROVIDER", "LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValidationError):
        AgentSettings(_env_file=None)


def test_settings_defaults_support_prompt_caching_and_instant_barge_in():
    settings = _make_settings()
    assert settings.enable_prompt_caching is True
    assert settings.barge_in_mode == "instant"
    assert settings.enable_smart_turn is True
    assert settings.stt_provider == "stub"
    assert settings.tts_provider == "stub"
    assert settings.llm_model == "openai/gpt-4o-mini"
    assert settings.llm_temperature == 1.0
    assert settings.llm_max_retries == 1
    assert settings.llm_request_timeout == 15.0


def test_secret_str_masks_api_keys_in_logs_and_repr():
    settings = _make_settings(
        stt_api_key="stt-super-secret",
        tts_api_key="tts-super-secret",
        llm_api_key="llm-super-secret",
    )
    rendered = repr(settings)
    assert "stt-super-secret" not in rendered
    assert "tts-super-secret" not in rendered
    assert "llm-super-secret" not in rendered
    assert "**********" in rendered
    assert settings.llm_api_key.get_secret_value() == "llm-super-secret"


def test_turn_strategies_switch_between_instant_and_min_words():
    instant_settings = _make_settings(barge_in_mode="instant")
    instant_strategies, _ = build_turn_strategies(instant_settings)
    assert instant_strategies.start is not None
    assert any(isinstance(s, VADUserTurnStartStrategy) for s in instant_strategies.start)
    assert instant_strategies.stop is not None
    assert any(isinstance(s, TurnAnalyzerUserTurnStopStrategy) for s in instant_strategies.stop)

    strict_settings = _make_settings(
        barge_in_mode="min_words",
        min_interruption_words=3,
    )
    strict_strategies, _ = build_turn_strategies(strict_settings)
    assert strict_strategies.start is not None
    assert len(strict_strategies.start) == 1
    assert isinstance(strict_strategies.start[0], MinWordsUserTurnStartStrategy)


def test_transport_params_cover_web_and_telephony():
    settings = _make_settings()
    params = build_transport_params(settings)
    assert "webrtc" in params
    for key in TELEPHONY_TRANSPORTS:
        assert key in params
        ws_params = params[key]()
        assert ws_params.audio_in_enabled is True
        assert ws_params.audio_out_enabled is True


def test_provider_stubs_and_unknown_provider_error():
    settings = _make_settings()
    assert isinstance(create_stt_service(settings), CustomSTTService)
    assert isinstance(create_tts_service(settings), CustomTTSService)

    assert "stub" in stt_registry.available()
    assert "stub" in tts_registry.available()

    bad_settings = _make_settings(stt_provider="nonexistent")
    with pytest.raises(ValueError, match="Unknown STT provider"):
        create_stt_service(bad_settings)


def test_tool_registry_builds_schema_when_tools_registered():
    registry = ToolRegistry()
    schema = FunctionSchema(
        name="lookup_order",
        description="Look up an order status",
        properties={"order_id": {"type": "string"}},
        required=["order_id"],
    )
    registry.register(schema)
    tools_schema = registry.build_tools_schema()
    assert tools_schema is not None


@pytest.mark.asyncio
async def test_create_voice_agent_wires_full_pipeline_and_worker():
    settings = _make_settings()
    transport = _DummyTransport()
    bundle = create_voice_agent(transport=transport, settings=settings)

    assert bundle.pipeline is not None
    assert bundle.worker is not None
    assert isinstance(bundle.stt, CustomSTTService)
    assert isinstance(bundle.llm, LangchainProcessor)
    assert isinstance(bundle.tts, CustomTTSService)

    processors = bundle.pipeline.processors
    assert transport.input() in processors
    assert bundle.stt in processors
    assert bundle.user_aggregator in processors
    assert bundle.llm in processors
    assert bundle.tts in processors
    assert transport.output() in processors
    assert bundle.assistant_aggregator in processors
    assert processors.index(bundle.stt) < processors.index(bundle.user_aggregator)
    assert processors.index(bundle.user_aggregator) < processors.index(bundle.llm)
    assert processors.index(bundle.llm) < processors.index(bundle.tts)
    assert processors.index(bundle.tts) < processors.index(transport.output())


def test_provider_override_takes_precedence():
    settings = _make_settings(stt_provider="nonexistent")
    custom_stt = CustomSTTService(sample_rate=8000)
    assert create_stt_service(settings, override=custom_stt) is custom_stt


def test_prompts_and_langchain_agent_build_with_litellm():
    assert package_version("litellm") == "1.108.31"

    settings = _make_settings(
        llm_model="anthropic/claude-3-5-sonnet-20241022",
        llm_api_key="test-key",
    )
    assert get_system_prompt(settings) == settings.system_instruction
    assert DEFAULT_SYSTEM_PROMPT

    chat_model = create_chat_model(settings)
    assert isinstance(chat_model, ChatLiteLLM)
    assert chat_model.streaming is True
    assert chat_model.model == "anthropic/claude-3-5-sonnet-20241022"
    assert chat_model.max_retries == 1
    assert chat_model.request_timeout == 15.0
    assert "cache_control_injection_points" in chat_model.model_kwargs

    openai_settings = _make_settings(
        llm_model="openai/gpt-4o-mini",
        llm_api_key="test-key",
        llm_max_retries=2,
        llm_request_timeout=10.0,
    )
    openai_chat_model = create_chat_model(openai_settings)
    assert openai_chat_model.max_retries == 2
    assert openai_chat_model.request_timeout == 10.0
    assert "cache_control_injection_points" not in openai_chat_model.model_kwargs

    single_agent = build_single_agent(settings=settings, model=chat_model, name="main_agent")
    assert isinstance(single_agent, CompiledStateGraph)

    processor = build_agent_processor(settings=settings, graph=single_agent)
    assert isinstance(processor, LangchainProcessor)


def test_sarvam_stt_and_tts_support_litellm_style_provider_model_and_key():
    settings = _make_settings(
        stt_provider="sarvam/saaras:v4",
        stt_language="en-IN",
        stt_api_key="sarvam-test-key",
        tts_provider="sarvam/bulbul:v4-flash",
        tts_language="en-IN",
        tts_api_key="sarvam-test-key",
    )
    stt = create_stt_service(settings)
    tts = create_tts_service(settings)
    assert isinstance(stt, SarvamSTTService)
    assert isinstance(tts, SarvamTTSService)

    # Also works with bare provider name (delegating default model choice to Pipecat)
    bare_settings = _make_settings(
        stt_provider="sarvam",
        stt_api_key="sarvam-test-key",
        tts_provider="sarvam",
        tts_api_key="sarvam-test-key",
    )
    assert isinstance(create_stt_service(bare_settings), SarvamSTTService)
    assert isinstance(create_tts_service(bare_settings), SarvamTTSService)

    missing_key_settings = _make_settings(stt_provider="sarvam")
    with pytest.raises(ValueError, match="Missing API key for 'sarvam'"):
        create_stt_service(missing_key_settings)


@pytest.mark.asyncio
async def test_graph_to_streaming_runnable_filters_tool_chunks():
    class _FakeGraph:
        async def astream(self, payload, config=None, stream_mode=None):
            assert payload == {"messages": [{"role": "user", "content": "hello"}]}
            assert config["configurable"]["thread_id"] == "sess-1"
            assert stream_mode == "messages"
            yield AIMessageChunk(content="Hi "), {"langgraph_node": "model"}
            yield (
                AIMessageChunk(
                    content="",
                    tool_call_chunks=[{"name": "lookup", "args": "{}", "id": "1", "index": 0}],
                ),
                {"langgraph_node": "model"},
            )
            yield AIMessageChunk(content="tool output"), {"langgraph_node": "tools"}
            yield AIMessageChunk(content="there!"), {"langgraph_node": "model"}

    runnable = graph_to_streaming_runnable(_FakeGraph())
    tokens = [
        chunk.text
        async for chunk in runnable.astream(
            {"input": "hello"},
            config={"configurable": {"session_id": "sess-1"}},
        )
    ]
    assert tokens == ["Hi ", "there!"]


def test_telephony_server_routes_and_websocket_endpoint(monkeypatch):
    from pipecat.runner.types import WebSocketRunnerArguments

    import voice_agent.server as server_module

    captured: list[WebSocketRunnerArguments] = []

    async def _fake_bot(runner_args: WebSocketRunnerArguments) -> None:
        captured.append(runner_args)

    monkeypatch.setattr(server_module, "bot", _fake_bot)
    client = TestClient(server_module.create_app())

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    twiml_resp = client.post("/twiml", headers={"x-forwarded-host": "demo.ngrok.io"})
    assert twiml_resp.status_code == 200
    assert '<Stream url="wss://demo.ngrok.io/ws" />' in twiml_resp.text

    with client.websocket_connect("/ws"):
        pass

    assert len(captured) == 1
    assert isinstance(captured[0], WebSocketRunnerArguments)
    assert captured[0].handle_sigint is False


@pytest.mark.asyncio
async def test_pipeline_error_handler_distinguishes_recoverable_and_unusable(monkeypatch):
    transport = _DummyTransport()
    settings = _make_settings(llm_api_key="test-key")
    bundle = create_voice_agent(transport=transport, settings=settings)

    end_reasons: list[str | None] = []

    async def _fake_end(*, reason: str | None = None) -> None:
        end_reasons.append(reason)

    monkeypatch.setattr(bundle.worker, "end", _fake_end)

    # Recoverable error (processor stays usable) should not terminate the worker
    await bundle.worker._call_event_handler(
        "on_pipeline_error",
        ErrorFrame(error="transient timeout", processor=bundle.stt),
    )
    if bundle.worker._event_tasks:
        await asyncio.gather(*(t for _, t in list(bundle.worker._event_tasks)))
    assert end_reasons == []

    # Permanent error (processor marked unusable) should gracefully end the worker
    await bundle.stt.set_usable(False)
    await bundle.worker._call_event_handler(
        "on_pipeline_error",
        ErrorFrame(error="invalid api key", processor=bundle.stt),
    )
    if bundle.worker._event_tasks:
        await asyncio.gather(*(t for _, t in list(bundle.worker._event_tasks)))
    assert end_reasons == ["unusable processor: invalid api key"]


def test_session_id_isolates_langchain_processor_participants():
    settings = _make_settings(llm_api_key="test-key")
    bundle_a = create_voice_agent(transport=_DummyTransport(), settings=settings)
    bundle_b = create_voice_agent(transport=_DummyTransport(), settings=settings)
    assert isinstance(bundle_a.llm, StreamingLangchainProcessor)
    assert isinstance(bundle_b.llm, StreamingLangchainProcessor)
    assert bundle_a.session_id != bundle_b.session_id
    assert bundle_a.llm._participant_id == bundle_a.session_id
    assert bundle_b.llm._participant_id == bundle_b.session_id

    explicit = create_voice_agent(
        transport=_DummyTransport(),
        settings=settings,
        session_id="call-123",
    )
    assert explicit.session_id == "call-123"
    assert explicit.llm._participant_id == "call-123"


@pytest.mark.asyncio
async def test_streaming_langchain_processor_emits_llm_text_frame_and_ttfb(monkeypatch):
    async def _normal_stream(_payload, config=None):
        yield AIMessageChunk(content="")
        yield AIMessageChunk(content="Hello ")
        yield AIMessageChunk(content="world!")

    proc = StreamingLangchainProcessor(chain=RunnableLambda(_normal_stream))
    assert proc.can_generate_metrics() is True

    pushed = []
    events: list[str] = []

    async def _fake_push(frame, direction=None):
        pushed.append(frame)

    async def _fake_start(*, start_time=None):
        events.append("start")

    async def _fake_stop(*, end_time=None):
        events.append("stop")

    async def _fake_cancel():
        events.append("cancel")

    monkeypatch.setattr(proc, "push_frame", _fake_push)
    monkeypatch.setattr(proc, "start_ttfb_metrics", _fake_start)
    monkeypatch.setattr(proc, "stop_ttfb_metrics", _fake_stop)
    monkeypatch.setattr(proc, "cancel_ttfb_metrics", _fake_cancel)

    await proc._ainvoke("hi")
    assert isinstance(pushed[0], LLMFullResponseStartFrame)
    assert [f.text for f in pushed if isinstance(f, LLMTextFrame)] == ["Hello ", "world!"]
    assert isinstance(pushed[-1], LLMFullResponseEndFrame)
    assert events == ["start", "stop"]

    # Cancellation during streaming cancels TTFB metrics and omits trailing end frame
    async def _cancelled_stream(_payload, config=None):
        raise asyncio.CancelledError()
        yield  # pragma: no cover

    cancel_proc = StreamingLangchainProcessor(chain=RunnableLambda(_cancelled_stream))
    cancel_pushed = []
    cancel_events: list[str] = []

    async def _fake_cancel_push(frame, direction=None):
        cancel_pushed.append(frame)

    async def _c_start(*, start_time=None):
        cancel_events.append("start")

    async def _c_stop(*, end_time=None):
        cancel_events.append("stop")

    async def _c_cancel():
        cancel_events.append("cancel")

    monkeypatch.setattr(cancel_proc, "push_frame", _fake_cancel_push)
    monkeypatch.setattr(cancel_proc, "start_ttfb_metrics", _c_start)
    monkeypatch.setattr(cancel_proc, "stop_ttfb_metrics", _c_stop)
    monkeypatch.setattr(cancel_proc, "cancel_ttfb_metrics", _c_cancel)

    with pytest.raises(asyncio.CancelledError):
        await cancel_proc._ainvoke("interrupt me")
    assert cancel_events == ["start", "cancel"]
    assert not any(isinstance(f, LLMFullResponseEndFrame) for f in cancel_pushed)


@pytest.mark.asyncio
async def test_clause_text_aggregator_splits_flushes_and_resets():
    agg = ClauseTextAggregator(min_chars=15)
    chunks = [
        item.text
        async for item in agg.aggregate("Okay, let me check that order for you, right now. ")
    ]
    assert chunks == ["Okay, let me check that order for you,", "right now."]

    # Decimals must not split early; flush returns remaining tail
    decimal_chunks = [item.text async for item in agg.aggregate("Version 3.14 is live")]
    assert decimal_chunks == []
    flushed = await agg.flush()
    assert flushed is not None
    assert flushed.text == "Version 3.14 is live"
    assert await agg.flush() is None

    # Interruption clears buffered text
    _ = [item.text async for item in agg.aggregate("Pending words")]
    await agg.handle_interruption()
    assert agg.text.text == ""
    assert await agg.flush() is None

    # Reset also clears buffered text and Devanagari danda splits sentences
    danda_chunks = [item.text async for item in agg.aggregate("नमस्ते। कैसे हैं")]
    assert danda_chunks == ["नमस्ते।"]
    await agg.reset()
    assert agg.text.text == ""


def test_tts_aggregation_mode_and_sarvam_buffer_settings():
    sentence_tts = create_tts_service(
        _make_settings(
            tts_provider="sarvam/bulbul:v4-flash",
            tts_api_key="sarvam-test-key",
            tts_aggregation_mode="sentence",
        )
    )
    assert sentence_tts._text_aggregation_mode == TextAggregationMode.SENTENCE

    clause_tts = create_tts_service(
        _make_settings(
            tts_provider="sarvam/bulbul:v4-flash",
            tts_language="en-IN",
            tts_api_key="sarvam-test-key",
            tts_aggregation_mode="clause",
            tts_clause_min_chars=18,
            tts_min_buffer_size=30,
            tts_max_chunk_length=120,
        )
    )
    assert isinstance(clause_tts._text_aggregator, ClauseTextAggregator)
    assert clause_tts._settings.min_buffer_size == 30
    assert clause_tts._settings.max_chunk_length == 120

    token_tts = create_tts_service(
        _make_settings(
            tts_provider="sarvam/bulbul:v4-flash",
            tts_api_key="sarvam-test-key",
            tts_aggregation_mode="token",
        )
    )
    assert token_tts._text_aggregation_mode == TextAggregationMode.TOKEN


def test_default_observers_wire_user_bot_latency_and_respect_override():
    default_settings = _make_settings(llm_api_key="test-key")
    default_observers = build_default_observers(default_settings)
    assert any(isinstance(o, UserBotLatencyObserver) for o in default_observers)
    assert not any(isinstance(o, ServiceMetricsObserver) for o in default_observers)

    bundle = create_voice_agent(transport=_DummyTransport(), settings=default_settings)
    assert any(isinstance(o, UserBotLatencyObserver) for o in bundle.worker._observer._observers)

    verbose_settings = _make_settings(
        llm_api_key="test-key",
        enable_service_metrics_logging=True,
    )
    verbose_observers = build_default_observers(verbose_settings)
    assert any(isinstance(o, UserBotLatencyObserver) for o in verbose_observers)
    assert any(isinstance(o, ServiceMetricsObserver) for o in verbose_observers)

    class _CustomObserver(BaseObserver):
        async def on_push_frame(self, data: FramePushed):
            pass

    custom = _CustomObserver()
    override_bundle = create_voice_agent(
        transport=_DummyTransport(),
        settings=default_settings,
        observers=[custom],
    )
    assert custom in override_bundle.worker._observer._observers
    assert not any(
        isinstance(o, UserBotLatencyObserver) for o in override_bundle.worker._observer._observers
    )
