from __future__ import annotations

from collections import deque

from rag_cli.core.models import Turn


class ConversationMemory:
    def __init__(self, llm_client, max_recent_turns: int = 6) -> None:
        self.llm_client = llm_client
        self.max_recent_turns = max_recent_turns
        self.summary = ""
        self.turns: deque[Turn] = deque()

    def recent_turns(self) -> list[Turn]:
        return list(self.turns)

    def record_turn(self, user: str, assistant: str, sources: list[str]) -> None:
        self.turns.append(Turn(user=user, assistant=assistant, sources=sources))
        if len(self.turns) <= self.max_recent_turns:
            return
        overflow_count = len(self.turns) - self.max_recent_turns
        overflow = [self.turns.popleft() for _ in range(overflow_count)]
        self.summary = self._summarize_overflow(overflow)

    def _summarize_overflow(self, turns: list[Turn]) -> str:
        fallback = self._fallback_summary(turns)
        try:
            summary = self.llm_client.summarize_turns(self.summary, turns)
        except Exception:
            summary = ""
        summary = summary.strip()
        if summary:
            return summary
        return "\n".join(part for part in [self.summary.strip(), fallback] if part).strip()

    @staticmethod
    def _fallback_summary(turns: list[Turn]) -> str:
        lines = []
        for turn in turns:
            sources = f" Sources: {', '.join(turn.sources)}." if turn.sources else ""
            lines.append(f"User asked about {turn.user} Assistant answered: {turn.assistant}.{sources}")
        return " ".join(lines).strip()
