from pathlib import Path

from llama_index.retrievers.bm25 import BM25Retriever

from research_assistant.rag.ingest import load_documents, split_documents
from research_assistant.rag.ingest import iter_source_files
from research_assistant.schemas import RetrievedChunk


class LlamaIndexBM25Retriever:
    def __init__(
        self,
        raw_data_dir: Path,
        chunk_size: int = 512,
        chunk_overlap: int = 80,
    ) -> None:
        self.raw_data_dir = raw_data_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._node_count = 0
        self._retriever = self._build_retriever()

    def search(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        if self._retriever is None or not query.strip():
            return []

        self._retriever.similarity_top_k = min(top_k, self._node_count)
        node_results = self._retriever.retrieve(query)
        chunks = []
        for node_result in node_results:
            node = node_result.node
            source = (
                node.metadata.get("file_path")
                or node.metadata.get("file_name")
                or node.node_id
            )
            chunks.append(
                RetrievedChunk(
                    text=node.get_content(),
                    source=str(source),
                    score=node_result.score,
                    metadata={
                        "node_id": node.node_id,
                        "file_name": node.metadata.get("file_name"),
                    },
                )
            )
        return chunks

    def _build_retriever(self):
        documents = load_documents(self.raw_data_dir)
        nodes = split_documents(
            documents=documents,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        if not nodes:
            return None

        self._node_count = len(nodes)
        return BM25Retriever.from_defaults(
            nodes=nodes,
            similarity_top_k=1,
            skip_stemming=True,
        )


class KeywordRetriever:
    def __init__(self, raw_data_dir: Path) -> None:
        self.raw_data_dir = raw_data_dir

    def search(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        terms = [term.lower() for term in query.split() if term.strip()]
        if not terms:
            return []

        chunks = []
        for path in iter_source_files(self.raw_data_dir):
            text = path.read_text(encoding="utf-8", errors="ignore")
            score = self._score(text, terms)
            if score <= 0:
                continue
            chunks.append(
                RetrievedChunk(
                    text=self._preview(text, terms),
                    source=str(path),
                    score=score,
                )
            )

        chunks.sort(key=lambda chunk: chunk.score or 0, reverse=True)
        return chunks[:top_k]

    def _score(self, text: str, terms: list[str]) -> float:
        lowered = text.lower()
        return float(sum(lowered.count(term) for term in terms))

    def _preview(self, text: str, terms: list[str], width: int = 800) -> str:
        lowered = text.lower()
        first_hit = min(
            [lowered.find(term) for term in terms if lowered.find(term) >= 0],
            default=0,
        )
        start = max(first_hit - width // 4, 0)
        return text[start : start + width].strip()
