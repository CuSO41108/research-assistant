from pathlib import Path

from llama_index.core import Document, SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.retrievers.bm25 import BM25Retriever


def iter_source_files(raw_data_dir: Path):
    for pattern in ("*.md", "*.txt"):
        yield from raw_data_dir.rglob(pattern)


def load_documents(raw_data_dir: Path) -> list[Document]:
    if not raw_data_dir.exists():
        return []

    return SimpleDirectoryReader(
        input_dir=str(raw_data_dir),
        required_exts=[".md", ".txt"],
        recursive=True,
        filename_as_id=True,
    ).load_data()


def split_documents(
    documents: list[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[BaseNode]:
    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.get_nodes_from_documents(documents)


def build_index(
    raw_data_dir: Path,
    index_dir: Path,
    chunk_size: int = 512,
    chunk_overlap: int = 80,
) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    documents = load_documents(raw_data_dir)
    nodes = split_documents(
        documents=documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not nodes:
        return

    retriever = BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=min(4, len(nodes)),
        skip_stemming=True,
    )
    retriever.persist(str(index_dir))
