import re
from pathlib import Path
from urllib.parse import quote

from research_assistant.schemas import EvidenceItem, RetrievedChunk


def chunks_to_evidence(
    question: str,
    chunks: list[RetrievedChunk],
    start_id: int = 1,
) -> list[EvidenceItem]:
    evidence = []
    for offset, chunk in enumerate(chunks):
        evidence.append(
            EvidenceItem(
                id=start_id + offset,
                question=question,
                text=chunk.text.strip(),
                source=chunk.source,
                score=chunk.score,
                metadata=dict(chunk.metadata),
            )
        )
    return evidence


def select_evidence(
    items: list[EvidenceItem],
    limit: int = 8,
) -> list[EvidenceItem]:
    selected = []
    seen = set()
    for item in sorted(items, key=_rank_key):
        fingerprint = _fingerprint(item)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        selected.append(item)
        if len(selected) >= limit:
            break

    for index, item in enumerate(selected, start=1):
        item.id = index
    return selected


def evidence_to_context(
    evidence: list[EvidenceItem],
    max_chars_per_item: int = 1200,
) -> str:
    if not evidence:
        return "No local evidence was found."

    lines = ["Evidence:"]
    for item in evidence:
        score = "" if item.score is None else f" score={item.score:.3f}"
        text = item.text
        if len(text) > max_chars_per_item:
            text = f"{text[:max_chars_per_item].rstrip()}\n...[truncated]"
        lines.append(
            f"[{item.id}] {item.source}{score}\n"
            f"Research question: {item.question}\n"
            f"{text}"
        )
    return "\n\n".join(lines)


def format_source_link(source: str) -> str:
    if source.startswith(("http://", "https://")):
        return f"[{source}]({source})"

    path = Path(source)
    label = path.name or source
    if path.exists() or path.is_absolute():
        return f"[{label}]({_path_to_file_url(path)})"

    return source


def evidence_to_records(evidence: list[EvidenceItem]) -> list[dict]:
    return [
        {
            "id": item.id,
            "question": item.question,
            "source": item.source,
            "source_link": format_source_link(item.source),
            "score": item.score,
            "text": item.text,
            "metadata": item.metadata,
        }
        for item in evidence
    ]


def _rank_key(item: EvidenceItem):
    score = item.score if item.score is not None else 0
    return (-score, item.source, item.text[:80])


def _fingerprint(item: EvidenceItem) -> tuple[str, str]:
    normalized_text = re.sub(r"\s+", " ", item.text.lower()).strip()
    return (item.source, normalized_text[:220])


def _path_to_file_url(path: Path) -> str:
    try:
        return path.resolve().as_uri()
    except ValueError:
        normalized = quote(str(path).replace("\\", "/"))
        return f"file:///{normalized}"
