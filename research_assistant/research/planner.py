import json
import re
from collections.abc import Sequence

from research_assistant.llm import LLMClient
from research_assistant.schemas import Message, ResearchPlan


class ResearchPlanner:
    def __init__(self, llm: LLMClient, max_questions: int = 4) -> None:
        self.llm = llm
        self.max_questions = max_questions

    def plan(self, topic: str, recent_messages: Sequence[Message]) -> ResearchPlan:
        topic = topic.strip()
        if not topic:
            return ResearchPlan(topic="", brief="", questions=[])

        messages = [
            Message(
                role="system",
                content=(
                    "You are planning a small local-document research task. "
                    "Return only compact JSON with keys: brief, questions. "
                    "questions must be a list of focused search questions."
                ),
            ),
            *recent_messages[-4:],
            Message(
                role="user",
                content=(
                    f"Topic: {topic}\n"
                    f"Create one research brief and {self.max_questions} search "
                    "questions. Keep the language consistent with the topic."
                ),
            ),
        ]

        raw_plan = self.llm.complete(messages)
        parsed = self._parse_plan(topic=topic, raw_plan=raw_plan)
        if parsed is not None:
            return parsed

        return self._fallback_plan(topic)

    def _parse_plan(self, topic: str, raw_plan: str) -> ResearchPlan | None:
        data = self._loads_json_object(raw_plan)
        if not isinstance(data, dict):
            return None

        brief = str(data.get("brief", "")).strip()
        questions = data.get("questions", [])
        if not isinstance(questions, list):
            return None

        clean_questions = [
            str(question).strip()
            for question in questions
            if str(question).strip()
        ][: self.max_questions]

        if not brief or not clean_questions:
            return None

        return ResearchPlan(topic=topic, brief=brief, questions=clean_questions)

    def _loads_json_object(self, text: str):
        text = text.strip()
        if not text:
            return None

        fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
        if fenced_match:
            text = fenced_match.group(1)
        elif "{" in text and "}" in text:
            text = text[text.find("{") : text.rfind("}") + 1]

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    def _fallback_plan(self, topic: str) -> ResearchPlan:
        return ResearchPlan(
            topic=topic,
            brief=f"围绕“{topic}”整理本地资料中的定义、关键机制、差异和实践注意点。",
            questions=[
                f"{topic} 的核心定义是什么？",
                f"{topic} 的关键机制或组成部分是什么？",
                f"{topic} 和相关概念有什么区别？",
                f"{topic} 在实践中有哪些限制或注意事项？",
            ][: self.max_questions],
        )
