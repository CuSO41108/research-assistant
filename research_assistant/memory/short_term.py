from collections import deque

from research_assistant.schemas import Message


class ShortTermMemory:
    def __init__(self, max_messages: int = 12) -> None:
        self._messages = deque(maxlen=max_messages)

    def add(self, message: Message) -> None:
        self._messages.append(message)

    def recent(self) -> list[Message]:
        return list(self._messages)

    def clear(self) -> None:
        self._messages.clear()

