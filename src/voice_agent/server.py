"""Standalone FastAPI server with an explicit telephony WebSocket endpoint.

Exposes:
- ``GET /health``: Liveness probe
- ``POST /twiml``: Returns TwiML connecting a call to ``wss://<host>/ws``
- ``WS /ws``: Auto-detects Twilio / Exotel / Telnyx / Plivo streams and runs
  the shared ``bot()`` pipeline
"""

from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import Response
from loguru import logger
from pipecat.runner.types import WebSocketRunnerArguments

from voice_agent.bot import bot


def create_app() -> FastAPI:
    """Build the FastAPI application for telephony WebSocket connections."""
    app = FastAPI(title="Pipecat Voice Agent Telephony Server")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/twiml")
    async def twiml_webhook(request: Request) -> Response:
        host = request.headers.get("x-forwarded-host") or request.headers.get(
            "host", "localhost:8000"
        )
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<Response>\n"
            "  <Connect>\n"
            f'    <Stream url="wss://{host}/ws" />\n'
            "  </Connect>\n"
            "</Response>"
        )
        return Response(content=xml, media_type="application/xml")

    @app.websocket("/ws")
    async def telephony_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        logger.info("Accepted telephony WebSocket connection on /ws")
        runner_args = WebSocketRunnerArguments(websocket=websocket)
        try:
            await bot(runner_args)
        except ValueError as exc:
            logger.warning(f"Telephony WebSocket closed before handshake: {exc}")

    return app


app = create_app()
