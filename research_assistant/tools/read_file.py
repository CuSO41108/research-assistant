from pathlib import Path
from typing import Any

from research_assistant.schemas import ToolResult
from research_assistant.tools.registry import Tool


def make_read_file_tool(root_dir: Path) -> Tool:
    def handler(arguments: dict[str, Any]) -> ToolResult:
        relative_path = Path(str(arguments.get("path", "")))
        target = (root_dir / relative_path).resolve()
        if root_dir.resolve() not in target.parents and target != root_dir.resolve():
            return ToolResult(
                name="read_file",
                content="",
                ok=False,
                error="Path is outside the allowed root directory.",
            )

        return ToolResult(
            name="read_file",
            content=target.read_text(encoding="utf-8", errors="ignore"),
        )

    return Tool(
        name="read_file",
        description="Read a text file from the allowed project directory.",
        handler=handler,
    )

