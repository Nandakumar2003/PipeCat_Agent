"""Streaming adapter utilities for LangChain/LangGraph runnables in Pipecat."""

from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda


def graph_to_streaming_runnable(
    graph: Any,
    *,
    input_key: str = "input",
    default_thread_id: str = "default",
) -> Runnable[dict[str, Any], AIMessageChunk | str]:
    """Adapt a compiled ``create_agent`` graph for Pipecat's ``LangchainProcessor``."""

    async def _stream_graph(
        payload: dict[str, Any],
        config: RunnableConfig | None = None,
    ) -> AsyncIterator[AIMessageChunk | str]:
        user_text = str(payload.get(input_key, "")).strip()
        if not user_text:
            return

        configurable = dict((config or {}).get("configurable", {}))
        thread_id = (
            configurable.get("thread_id")
            or configurable.get("session_id")
            or default_thread_id
        )
        graph_config: RunnableConfig = {
            **(config or {}),
            "configurable": {**configurable, "thread_id": str(thread_id)},
        }

        async for chunk, metadata in graph.astream(
            {"messages": [{"role": "user", "content": user_text}]},
            config=graph_config,
            stream_mode="messages",
        ):
            # Only forward assistant text chunks (skip tool-call chunks & tool outputs)
            if isinstance(chunk, AIMessageChunk) and not chunk.tool_call_chunks:
                node = (metadata or {}).get("langgraph_node", "")
                if node != "tools" and chunk.text:
                    yield chunk

    return RunnableLambda(_stream_graph)
