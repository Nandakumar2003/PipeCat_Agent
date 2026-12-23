# Pipecat Voice AI Agent Skeleton

A modular, production-ready real-time voice agent skeleton built on **Pipecat** (`pipecat-ai` >= 1.18), **LangChain** (`create_agent` + **LangGraph** `InMemorySaver`), **LiteLLM**, and **FastAPI**. It is designed as an extensible foundation where you can plug in your own STT, LLM, TTS, prompts, and tools while keeping one unified, low-latency conversation pipeline across both browser WebRTC and phone calls.

---

## Architecture Overview

![Pipecat Voice AI Agent — End-to-End Architecture](docs/images/architecture.jpg)

### Core Pipeline Flow

Both **Browser WebRTC** and **Telephony WebSockets** resolve through [`transports/factory.py`](src/voice_agent/transports/factory.py) into the same frame pipeline assembled in [`core/pipeline.py`](src/voice_agent/core/pipeline.py):

```text
transport.input()
  -> STT (providers/stt.py: Sarvam / Deepgram / OpenAI / CustomSTTService)
  -> LLMUserAggregator + Turns (core/turns.py: SileroVAD + LocalSmartTurnV3 + Barge-In)
  -> [optional extra_pre_llm_processors]
  -> Agent Brain (agents/single_agent.py: LangchainProcessor -> graph_to_streaming_runnable -> create_agent)
  -> [optional extra_post_llm_processors]
  -> TTS (providers/tts.py: Sarvam / Cartesia / ElevenLabs / Deepgram / OpenAI / CustomTTSService)
  -> transport.output()
  -> LLMAssistantAggregator
```

### Key Design Pillars

- **Unified Web & Telephony Channels:** Run the identical conversation workflow over `SmallWebRTC` (`TransportParams`, RTVI-enabled) or telephony WebSockets (`FastAPIWebsocketParams` for Twilio, Telnyx, Plivo, Exotel, or raw WebSockets).
- **Zero-Hardcode Configuration:** All runtime knobs live in [`AgentSettings`](src/voice_agent/config.py) via Pydantic `BaseSettings`. `STT_PROVIDER`, `TTS_PROVIDER`, and `LLM_MODEL` are required from environment/`.env`, and API keys are wrapped in `SecretStr` so secrets never leak in logs or `repr()`.
- **Low-Latency Human-Like Turns:** Uses local CPU `SileroVADAnalyzer` (`vad_confidence=0.7`, `vad_start_secs=0.2`, `vad_stop_secs=0.2`) paired with `LocalSmartTurnAnalyzerV3` end-of-turn detection and two switchable barge-in modes:
  - `instant` (default): `VADUserTurnStartStrategy` + `TranscriptionUserTurnStartStrategy` for immediate interruption.
  - `min_words`: `MinWordsUserTurnStartStrategy` to ignore brief backchannels like *"yeah"* or *"uh-huh"*.
- **Prompt Caching Ready:** [`prompts/system.py`](src/voice_agent/prompts/system.py) and [`tools/registry.py`](src/voice_agent/tools/registry.py) keep static system instructions and tool definitions separate from mutable turn history. For `anthropic/*` and `bedrock/*` models, [`providers/llm.py`](src/voice_agent/providers/llm.py) injects `cache_control_injection_points` automatically when `ENABLE_PROMPT_CACHING=true`.
- **Voice-Safe Reliability:**
  - **Fast-fail LLM calls:** `ChatLiteLLM` defaults to `LLM_MAX_RETRIES=1` and `LLM_REQUEST_TIMEOUT=15.0`s to prevent long dead-air backoffs on live calls.
  - **Pipeline error classification:** [`core/lifecycle.py`](src/voice_agent/core/lifecycle.py) handles `on_pipeline_error`, `on_client_connected`, `on_user_turn_idle` (re-engagement up to `USER_IDLE_REENGAGE_LIMIT`), and `on_client_disconnected`. Recoverable errors log a warning and keep running; unrecoverable processor failures (`not frame.processor.is_usable`) terminate the worker gracefully via `worker.end(...)`.

---

## Project Mindmap & Structure

![Pipecat Voice Agent Skeleton — Project Mindmap](docs/images/mindmap.jpg)

```text
.
├── bot.py                                  # Root CLI entrypoint (delegates to voice_agent.bot)
├── pyproject.toml                          # uv project dependencies, ruff & pytest settings
├── .env.example                            # Complete documented environment template
├── Pipecat-Explained.pdf                   # Reference guide included in workspace
├── docs/images/
│   ├── architecture.jpg                    # End-to-end architecture diagram
│   └── mindmap.jpg                         # Codebase structure mindmap
├── src/voice_agent/
│   ├── __init__.py                         # Top-level public exports
│   ├── bot.py                              # Unified runner bot(runner_args) & cli_main()
│   ├── config.py                           # Pydantic BaseSettings & SecretStr config
│   ├── server.py                           # Standalone FastAPI server (/health, /twiml, /ws)
│   ├── agents/
│   │   └── single_agent.py                 # build_single_agent() & build_agent_processor()
│   ├── core/
│   │   ├── lifecycle.py                    # Connect, idle nudges, disconnect & on_pipeline_error
│   │   ├── pipeline.py                     # VoiceAgentBundle, build_pipeline(), create_voice_agent()
│   │   └── turns.py                        # SileroVAD, LocalSmartTurnV3 & barge-in strategies
│   ├── prompts/
│   │   └── system.py                       # Prefix-stable system & greeting prompts
│   ├── providers/
│   │   ├── llm.py                          # ChatLiteLLM initializer (streaming, cache, retries/timeout)
│   │   ├── stt.py                          # stt_registry, CustomSTTService & Sarvam/Deepgram/OpenAI
│   │   └── tts.py                          # tts_registry, CustomTTSService & Sarvam/Cartesia/ElevenLabs/...
│   ├── tools/
│   │   └── registry.py                     # ToolRegistry (BaseTool, FunctionSchema, DirectFunction)
│   ├── transports/
│   │   └── factory.py                      # WebRTC (TransportParams) & Telephony (FastAPIWebsocketParams)
│   └── utils/
│       ├── providers.py                    # ProviderRegistry, provider/model parser & secret resolver
│       └── streaming.py                    # graph_to_streaming_runnable (filters tool chunks/outputs)
└── tests/
    └── test_skeleton.py                    # 14 unit tests covering pipeline, providers, server & errors
```

---

## Quickstart

### 1. Prerequisites & Environment

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install dependencies
uv sync

# Copy the environment template and fill in your provider models & API keys
cp .env.example .env
```

Minimal `.env` example (using Sarvam STT/TTS + OpenAI via LiteLLM):

```env
STT_PROVIDER="sarvam/saaras:v4"
STT_LANGUAGE="en-IN"
TTS_PROVIDER="sarvam/bulbul:v4-flash"
TTS_LANGUAGE="en-IN"
SARVAM_API_KEY="your-sarvam-key"

LLM_MODEL="openai/gpt-4o-mini"
LLM_API_KEY="your-llm-key"
```

> **Offline Testing:** Set `STT_PROVIDER="stub"` and `TTS_PROVIDER="stub"` to exercise the pipeline wiring without external speech provider keys.

### 2. Run in Browser (WebRTC + RTVI)

```bash
uv run bot.py -t webrtc
```

Uses `TransportParams` with `16000` Hz input / `24000` Hz output audio by default and `enable_rtvi=True`.

### 3. Run for Telephony (Phone Calls)

Option A — **Pipecat Runner (Twilio with tunnel):**

```bash
uv run bot.py -t twilio -x your-subdomain.ngrok.io
```

Option B — **Standalone FastAPI WebSocket Server** (`src/voice_agent/server.py`):

```bash
uv run uvicorn voice_agent.server:app --host 0.0.0.0 --port 8000
```

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/health` | `GET` | Liveness probe returning `{"status": "ok"}` |
| `/twiml` | `POST` | Returns TwiML `<Connect><Stream url="wss://<host>/ws" /></Connect>` |
| `/ws` | `WS` | Accepts telephony WebSocket stream (auto-detects Twilio, Telnyx, Plivo, Exotel) and runs `bot()` |

> **Telephony Audio Rate Note:** Standard PSTN phone streams operate at **8000 Hz** (`AUDIO_IN_SAMPLE_RATE=8000` / `AUDIO_OUT_SAMPLE_RATE=8000` in `.env` when tuning specifically for narrowband telephony).

---

## Configuration Reference (`.env`)

| Group | Key Variables | Default | Notes |
| :--- | :--- | :--- | :--- |
| **Agent & Prompt** | `AGENT_NAME`, `SYSTEM_INSTRUCTION`, `GREET_ON_CONNECT`, `GREETING_PROMPT` | `"VoiceAgent"`, static prompt | Kept prefix-stable for LLM prompt caching |
| **STT (Required)** | `STT_PROVIDER`, `STT_MODEL`, `STT_LANGUAGE`, `STT_API_KEY` | **Required** | Supports `<provider>/<model>` syntax; `SARVAM_API_KEY` shared fallback |
| **TTS (Required)** | `TTS_PROVIDER`, `TTS_MODEL`, `TTS_VOICE`, `TTS_LANGUAGE`, `TTS_API_KEY` | **Required** | Supports `sarvam`, `cartesia`, `elevenlabs`, `deepgram`, `openai`, `stub` |
| **LLM (Required)** | `LLM_MODEL`, `LLM_TEMPERATURE`, `LLM_API_KEY`, `LLM_API_BASE` | **Required**, `1.0` | Routed through `ChatLiteLLM` (`streaming=True`) |
| **LLM Resilience** | `LLM_MAX_RETRIES`, `LLM_REQUEST_TIMEOUT`, `ENABLE_PROMPT_CACHING` | `1`, `15.0`, `true` | Low retry count (`0..3`) minimizes dead air on failed calls |
| **Audio** | `AUDIO_IN_SAMPLE_RATE`, `AUDIO_OUT_SAMPLE_RATE` | `16000`, `24000` | Must be `>= 8000` |
| **VAD & Turns** | `VAD_CONFIDENCE`, `VAD_START_SECS`, `VAD_STOP_SECS`, `ENABLE_SMART_TURN` | `0.7`, `0.2`, `0.2`, `true` | Uses local Silero VAD + `LocalSmartTurnAnalyzerV3` |
| **Barge-In** | `BARGE_IN_MODE`, `MIN_INTERRUPTION_WORDS`, `MIN_WORDS_USE_INTERIM` | `"instant"`, `2`, `true` | Switch to `"min_words"` to filter noisy backchannels |
| **Idle & RTVI** | `USER_IDLE_TIMEOUT_SECS`, `USER_IDLE_REENGAGE_LIMIT`, `PIPELINE_IDLE_TIMEOUT_SECS`, `ENABLE_METRICS`, `ENABLE_RTVI` | `8.0`, `2`, `300.0`, `true`, `true` | Controls nudge prompts, session timeout & usage telemetry |

---

## Extending the Skeleton

### Registering Custom STT / TTS Providers

Built-in providers resolve dynamically via `AudioProviderSpec` in [`providers/stt.py`](src/voice_agent/providers/stt.py) and [`providers/tts.py`](src/voice_agent/providers/tts.py). You can register custom providers or subclass `CustomSTTService` / `CustomTTSService`:

```python
from voice_agent import stt_registry, tts_registry

@stt_registry.register("my_stt")
def make_stt(settings):
    ...

@tts_registry.register("my_tts")
def make_tts(settings):
    ...
```

Or pass pre-built instances directly to `create_voice_agent(transport=..., settings=..., stt=..., llm=..., tts=...)`.

### Registering Tools with LangChain & Pipecat

[`ToolRegistry`](src/voice_agent/tools/registry.py) accepts LangChain `@tool` (`BaseTool`), plain Python callables, or Pipecat `FunctionSchema` objects and forwards them to both `build_single_agent()` (`create_agent`) and `LLMContext`:

```python
from langchain_core.tools import tool
from voice_agent import ToolRegistry, create_voice_agent

registry = ToolRegistry()

@registry.register
@tool
def lookup_order(order_id: str) -> str:
    """Look up customer order status by ID."""
    return f"Order {order_id} is out for delivery."

bundle = create_voice_agent(transport=transport, settings=settings, tool_registry=registry)
```

---

## Verification

Run linting and the unit test suite (`tests/test_skeleton.py`):

```bash
uv run ruff check src tests bot.py
uv run pytest -v
```
