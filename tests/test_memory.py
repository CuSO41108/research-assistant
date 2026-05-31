import json

from research_assistant.memory.long_term import LongTermMemory
from research_assistant.memory.session_summary import SessionSummaryMemory
from research_assistant.memory.short_term import ShortTermMemory
from research_assistant.schemas import Message


def test_short_term_memory_keeps_recent_messages():
    memory = ShortTermMemory(max_messages=2)
    memory.add(Message(role="user", content="one"))
    memory.add(Message(role="assistant", content="two"))
    memory.add(Message(role="user", content="three"))

    assert [message.content for message in memory.recent()] == ["two", "three"]


def test_session_summary_memory_persists_and_appends_notes(tmp_path):
    summary_path = tmp_path / "session_summary.txt"
    memory = SessionSummaryMemory(summary_path)

    memory.update("  Reviewed BM25 notes and citation requirements.  ")
    memory.append("Next: compare two retrieved passages.")

    assert memory.read() == (
        "Reviewed BM25 notes and citation requirements.\n\n"
        "Next: compare two retrieved passages."
    )
    assert SessionSummaryMemory(summary_path).read() == memory.read()

    memory.clear()

    assert memory.read() == ""
    assert summary_path.read_text(encoding="utf-8") == ""


def test_long_term_memory_jsonl_adds_records_and_searches_by_score(tmp_path):
    memory = LongTermMemory(tmp_path / "memories.jsonl")

    memory.add(
        {
            "text": "Session summaries keep unresolved research questions visible.",
            "kind": "workflow",
        }
    )
    memory.add("BM25 retrieval works well for small local document folders.")
    memory.add({"text": "Citation notes should include source filenames."})

    matches = memory.search("summary questions", top_k=2)

    assert len(memory.all()) == 3
    assert matches[0]["text"] == (
        "Session summaries keep unresolved research questions visible."
    )
    assert matches[0]["_score"] > 0


def test_long_term_memory_json_keeps_readable_record_list(tmp_path):
    memory_path = tmp_path / "memories.json"
    memory = LongTermMemory(memory_path)

    record = memory.add(
        "Prefer short, cited research answers.",
        kind="preference",
    )

    assert memory.all() == [record]
    assert json.loads(memory_path.read_text(encoding="utf-8")) == [record]
