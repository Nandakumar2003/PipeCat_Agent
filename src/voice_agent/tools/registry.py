"""Pluggable tool registry supporting Pipecat schemas and LangChain tools."""

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.tools import BaseTool
from pipecat.adapters.llm.schemas.direct_function import DirectFunction
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.utils.types import NOT_GIVEN, NotGiven

type ToolItem = BaseTool | FunctionSchema | DirectFunction | Callable[..., Any]


class ToolRegistry:
    """Collects tool definitions for ``create_agent`` and Pipecat ``LLMContext``.

    Keeping tool definitions static alongside ``system_instruction`` preserves
    provider prompt-caching prefixes across multi-turn conversations.
    """

    def __init__(self, tools: Sequence[ToolItem] | None = None) -> None:
        self._tools: list[ToolItem] = list(tools or [])

    @property
    def tools(self) -> tuple[ToolItem, ...]:
        """Return registered tools in insertion order."""
        return tuple(self._tools)

    def register(self, tool: ToolItem) -> ToolItem:
        """Register a tool schema, LangChain tool, or callable (usable as decorator)."""
        self._tools.append(tool)
        return tool

    def build_tools_schema(self) -> ToolsSchema | NotGiven:
        """Return a Pipecat ``ToolsSchema`` for Pipecat-compatible tools, else ``NOT_GIVEN``."""
        pipecat_tools: list[FunctionSchema | DirectFunction] = [
            t
            for t in self._tools
            if isinstance(t, FunctionSchema) or (callable(t) and not isinstance(t, BaseTool))
        ]
        if not pipecat_tools:
            return NOT_GIVEN
        return ToolsSchema(standard_tools=pipecat_tools)
