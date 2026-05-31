import sys

from research_assistant.config import settings
from research_assistant.harness import ResearchHarness
from research_assistant.llm import create_default_llm, create_llm_from_env
from research_assistant.memory.short_term import ShortTermMemory
from research_assistant.rag.retriever import LlamaIndexBM25Retriever
from research_assistant.tools.registry import ToolRegistry
from research_assistant.tools.read_file import make_read_file_tool
from research_assistant.tools.search_docs import make_search_docs_tool


def create_harness() -> ResearchHarness:
    retriever = LlamaIndexBM25Retriever(
        raw_data_dir=settings.raw_data_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    tools = ToolRegistry()
    tools.register(make_search_docs_tool(retriever))
    tools.register(make_read_file_tool(settings.raw_data_dir))

    return ResearchHarness(
        settings=settings,
        llm=create_default_llm(),
        tools=tools,
        short_term_memory=ShortTermMemory(max_messages=settings.short_term_turns * 2),
        router_llm=create_llm_from_env(
            prefix="RESEARCH_ROUTER",
            default_timeout_seconds=18,
            default_retry_attempts=1,
            default_max_tokens=500,
            name="router",
        ),
        reporter_llm=create_llm_from_env(
            prefix="RESEARCH_REPORTER",
            default_timeout_seconds=45,
            default_retry_attempts=1,
            default_max_tokens=1800,
            name="reporter",
        ),
    )


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] in {"--resume", "resume"}:
        harness = create_harness()
        print(harness.resume_latest().answer)
        return

    question = " ".join(args).strip()
    if not question:
        run_interactive()
        return

    harness = create_harness()
    print(harness.answer(question))


def run_interactive() -> None:
    harness = create_harness()
    print(
        "Research assistant ready. Type a topic/question, 'resume', or 'exit' to quit."
    )
    while True:
        question = input("Topic: ").strip()
        if question.lower() in {"exit", "quit"}:
            return
        if question.lower() == "resume":
            try:
                print(harness.resume_latest().answer)
            except ValueError as error:
                print(error)
            print()
            continue
        if not question:
            continue
        print(harness.answer(question))
        print()


if __name__ == "__main__":
    main()
