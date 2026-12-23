"""LangChain ``create_agent`` builder and Pipecat processor wiring."""

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer
from loguru import logger
from pipecat.frames.frames import LLMFullResponseEndFrame, LLMFullResponseStartFrame, LLMTextFrame
from pipecat.processors.frameworks.langchain import LangchainProcessor

from voice_agent.config import AgentSettings
from voice_agent.prompts import get_system_prompt
from voice_agent.providers.llm import create_chat_model
from voice_agent.utils import graph_to_streaming_runnable


class StreamingLangchainProcessor(LangchainProcessor):
    """``LangchainProcessor`` emitting ``LLMTextFrame`` and TTFB metrics.

    Adds three voice-critical behaviors missing from Pipecat's base processor:
    - Emits ``LLMTextFrame`` so ``UserBotLatencyObserver`` tracks first token time.
    - Calls ``start_ttfb_metrics()`` / ``stop_ttfb_metrics()`` for LLM latency breakdowns.
    - Cancels TTFB metrics and re-raises ``asyncio.CancelledError`` cleanly on barge-in
      without sending a trailing ``LLMFullResponseEndFrame``.
    """

    def can_generate_metrics(self) -> bool:
        """Enable Pipecat TTFB metrics reporting for LangChain responses."""
        return True

    @staticmethod
    def _extract_token_text(token: str | AIMessageChunk) -> str:
        match token:
            case str():
                return token
            case AIMessageChunk():
                return token.text
            case _:
                return ""

    async def _ainvoke(self, text: str) -> None:
        logger.debug(f"Invoking chain with {text}")
        await self.push_frame(LLMFullResponseStartFrame())
        await self.start_ttfb_metrics()
        ttfb_stopped = False
        try:
            async for token in self._chain.astream(
                {self._transcript_key: text},
                config={"configurable": {"session_id": self._participant_id}},
            ):
                value = self._extract_token_text(token)
                if not value:
                    continue
                if not ttfb_stopped:
                    await self.stop_ttfb_metrics()
                    ttfb_stopped = True
                frame = LLMTextFrame(value)
                frame.includes_inter_frame_spaces = True
                await self.push_frame(frame)
        except asyncio.CancelledError:
            if not ttfb_stopped:
                await self.cancel_ttfb_metrics()
            logger.debug(f"{self} generation cancelled on interruption")
            raise
        except GeneratorExit:
            if not ttfb_stopped:
                await self.cancel_ttfb_metrics()
            logger.warning(f"{self} generator was closed prematurely")
            await self.push_frame(LLMFullResponseEndFrame())
        except Exception as exc:
            if not ttfb_stopped:
                await self.cancel_ttfb_metrics()
            await self.push_error(error_msg=f"Unknown error occurred: {exc}", exception=exc)
            await self.push_frame(LLMFullResponseEndFrame())
        else:
            await self.push_frame(LLMFullResponseEndFrame())


def build_single_agent(
    *,
    settings: AgentSettings,
    model: str | BaseChatModel | None = None,
    tools: Sequence[BaseTool | Callable[..., Any] | dict[str, Any]] | None = None,
    system_prompt: str | None = None,
    checkpointer: Checkpointer | None = None,
    name: str | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Build and compile a LangChain ``create_agent`` graph with thread memory."""
    resolved_model = model if model is not None else create_chat_model(settings)
    resolved_prompt = system_prompt if system_prompt is not None else get_system_prompt(settings)
    resolved_checkpointer = checkpointer if checkpointer is not None else InMemorySaver()

    return create_agent(
        model=resolved_model,
        tools=list(tools or ()),
        system_prompt=resolved_prompt,
        checkpointer=resolved_checkpointer,
        name=name or settings.agent_name,
    )


def build_agent_processor(
    *,
    settings: AgentSettings,
    agent_runnable: Runnable[Any, Any] | None = None,
    graph: Any = None,
    tools: Sequence[Any] = (),
) -> StreamingLangchainProcessor:
    """Return a Pipecat ``StreamingLangchainProcessor`` backed by ``create_agent``."""
    if agent_runnable is not None:
        return StreamingLangchainProcessor(chain=agent_runnable)

    resolved_graph = (
        graph if graph is not None else build_single_agent(settings=settings, tools=tools)
    )
    return StreamingLangchainProcessor(chain=graph_to_streaming_runnable(resolved_graph))
