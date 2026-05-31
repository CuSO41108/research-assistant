from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from research_assistant.schemas import ToolResult


ToolHandler = Callable[[dict[str, Any]], ToolResult]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    handler: ToolHandler


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def run(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                name=name,
                content="",
                ok=False,
                error=f"Unknown tool: {name}",
            )

        try:
            return tool.handler(arguments)
        except Exception as error:
            return ToolResult(
                name=name,
                content="",
                ok=False,
                error=str(error),
            )

