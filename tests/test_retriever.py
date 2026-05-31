from research_assistant.rag.retriever import KeywordRetriever, LlamaIndexBM25Retriever


def test_keyword_retriever_finds_matching_text(tmp_path):
    doc = tmp_path / "note.md"
    doc.write_text("Agent memory stores useful context.", encoding="utf-8")

    results = KeywordRetriever(tmp_path).search("memory", top_k=1)

    assert len(results) == 1
    assert results[0].source == str(doc)


def test_llama_index_bm25_retriever_finds_matching_text(tmp_path):
    doc = tmp_path / "note.md"
    doc.write_text("Agent memory stores useful context.", encoding="utf-8")

    results = LlamaIndexBM25Retriever(tmp_path).search("memory", top_k=4)

    assert len(results) == 1
    assert results[0].source == str(doc)
