from research_assistant.config import Settings
from research_assistant.llm import LLMClient
from research_assistant.memory.long_term import LongTermMemory
from research_assistant.memory.short_term import ShortTermMemory
from research_assistant.research.reporter import ResearchReporter
from research_assistant.research.run_store import ResearchRunStore
from research_assistant.runtime.context_builder import RuntimeContextBuilder
from research_assistant.runtime.critic import ResearchCritic
from research_assistant.runtime.executor import ActionExecutor
from research_assistant.runtime.router import ToolRouter
from research_assistant.runtime.runtime import ResearchAgentRuntime
from research_assistant.schemas import Message, ResearchResult
from research_assistant.tools.registry import ToolRegistry


class ResearchHarness:
    """Compatibility wrapper around the state-driven research runtime."""

    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        tools: ToolRegistry,
        short_term_memory: ShortTermMemory,
        run_store: ResearchRunStore | None = None,
        long_term_memory: LongTermMemory | None = None,
        router_llm: LLMClient | None = None,
        reporter_llm: LLMClient | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.tools = tools
        self.short_term_memory = short_term_memory
        self.run_store = run_store or ResearchRunStore(settings.runs_dir)
        router_llm = router_llm or llm
        reporter_llm = reporter_llm or llm

        reporter = ResearchReporter(
            llm=reporter_llm,
            max_chars_per_evidence=settings.max_evidence_chars,
        )
        critic = ResearchCritic()
        executor = ActionExecutor(
            settings=settings,
            tools=tools,
            critic=critic,
            reporter=reporter,
        )
        router = ToolRouter(llm=router_llm, default_top_k=settings.top_k)
        context_builder = RuntimeContextBuilder(
            max_evidence_items=settings.max_evidence_items,
            max_evidence_chars=settings.max_evidence_chars,
        )
        self.runtime = ResearchAgentRuntime(
            settings=settings,
            router=router,
            executor=executor,
            context_builder=context_builder,
            run_store=self.run_store,
            short_term_memory=short_term_memory,
            long_term_memory=long_term_memory,
            reporter=reporter,
            critic=critic,
        )

    def answer(self, question: str) -> str:
        result = self.research(question)
        return result.answer

    def research(self, question: str) -> ResearchResult:
        result = self.runtime.run(question)
        self.short_term_memory.add(Message(role="user", content=question))
        self.short_term_memory.add(
            Message(role="assistant", content=result.answer[:4000])
        )
        return result

    def resume_latest(self) -> ResearchResult:
        result = self.runtime.resume_latest()
        self.short_term_memory.add(
            Message(role="assistant", content=result.answer[:4000])
        )
        return result
