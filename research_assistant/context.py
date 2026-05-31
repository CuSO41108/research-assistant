from research_assistant.schemas import Citation, ContextBundle, Message, RetrievedChunk


def build_context(
    question: str,
    recent_messages: list[Message],
    chunks: list[RetrievedChunk],
    notes: list[str] | None = None,
    max_evidence_chars: int = 1200,
    citation_snippet_chars: int = 180,
) -> ContextBundle:
    notes = notes or []
    citations = [
        Citation(
            source=chunk.source,
            snippet=chunk.text[:citation_snippet_chars].replace("\n", " "),
        )
        for chunk in chunks
    ]
    context_text = format_retrieved_context(
        chunks=chunks,
        max_evidence_chars=max_evidence_chars,
    )

    messages = [
        Message(
            role="system",
            content=(
                "You are a research assistant. Use the provided evidence before "
                "answering. Cite evidence with bracketed source numbers like [1]. "
                "If evidence is missing or weak, say what is insufficient instead "
                "of guessing."
            ),
        ),
        *recent_messages,
    ]

    if notes:
        messages.append(
            Message(
                role="tool",
                name="research_notes",
                content="\n".join(f"- {note}" for note in notes),
            )
        )

    if context_text:
        messages.append(
            Message(role="tool", name="retrieved_context", content=context_text)
        )

    messages.append(Message(role="user", content=question))

    return ContextBundle(
        messages=messages,
        chunks=chunks,
        citations=citations,
        notes=notes,
    )


def format_retrieved_context(
    chunks: list[RetrievedChunk],
    max_evidence_chars: int = 1200,
) -> str:
    if not chunks:
        return ""

    lines = ["Retrieved sources:"]
    for index, chunk in enumerate(chunks, start=1):
        score = "" if chunk.score is None else f" score={chunk.score:.3f}"
        text = chunk.text.strip()
        if len(text) > max_evidence_chars:
            text = f"{text[:max_evidence_chars].rstrip()}\n...[truncated]"
        lines.append(f"[{index}] {chunk.source}{score}\n{text}")
    return "\n\n".join(lines)
