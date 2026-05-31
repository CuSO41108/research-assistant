from typing import Any
from typing import Protocol

from research_assistant.schemas import RetrievedChunk
from research_assistant.schemas import ToolResult
from research_assistant.tools.registry import Tool


class DocumentRetriever(Protocol):
    def search(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        ...


def make_search_docs_tool(retriever: DocumentRetriever) -> Tool:
    def handler(arguments: dict[str, Any]) -> ToolResult:
        query = str(arguments.get("query", "")).strip()
        top_k = max(int(arguments.get("top_k", 4)), 1)
        chunks = retriever.search(query=query, top_k=top_k)
        content = "\n\n".join(
            f"[{index}] {chunk.source}\n{chunk.text}"
            for index, chunk in enumerate(chunks, start=1)
        )
        return ToolResult(
            name="search_docs",
            content=content,
            metadata={"chunks": chunks},
        )

    return Tool(
        name="search_docs",
        description="Search local research documents and return relevant chunks.",
        handler=handler,
    )
