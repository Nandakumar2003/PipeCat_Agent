"""LangChain ``create_agent`` builder and Pipecat processor wiring."""

from collections.abc import Callable, Sequence
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer
from pipecat.processors.frameworks.langchain import LangchainProcessor

from voice_agent.config import AgentSettings
from voice_agent.prompts import get_system_prompt
from voice_agent.providers.llm import create_chat_model
from voice_agent.utils import graph_to_streaming_runnable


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
) -> LangchainProcessor:
    """Return a Pipecat ``LangchainProcessor`` backed by LangChain ``create_agent``."""
    if agent_runnable is not None:
        return LangchainProcessor(chain=agent_runnable)

    resolved_graph = (
        graph if graph is not None else build_single_agent(settings=settings, tools=tools)
    )
    return LangchainProcessor(chain=graph_to_streaming_runnable(resolved_graph))
