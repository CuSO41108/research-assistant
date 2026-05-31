from research_assistant.schemas import Citation, RetrievedChunk


def citations_from_chunks(chunks: list[RetrievedChunk]) -> list[Citation]:
    return [
        Citation(source=chunk.source, snippet=chunk.text[:180].replace("\n", " "))
        for chunk in chunks
    ]

