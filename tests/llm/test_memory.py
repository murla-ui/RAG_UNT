from rag_cli.llm.memory import ConversationMemory
from rag_cli.core.models import Turn


class FakeLLM:
    def summarize_turns(self, summary, turns):
        return "summary:" + "|".join(turn.user for turn in turns)


class RollingFakeLLM:
    def summarize_turns(self, summary, turns):
        previous = summary or "none"
        users = "|".join(turn.user for turn in turns)
        return f"rolled:{previous}->{users}"


class FailingLLM:
    def summarize_turns(self, summary, turns):
        raise RuntimeError("temporary failure")


def test_memory_rolls_old_turns_into_summary():
    memory = ConversationMemory(FakeLLM(), max_recent_turns=2)
    memory.record_turn("Q1", "A1", ["204_ru.docx"])
    memory.record_turn("Q2", "A2", ["600_ru.docx"])
    memory.record_turn("Q3", "A3", [])

    assert len(memory.recent_turns()) == 2
    assert memory.recent_turns()[0].user == "Q2"
    assert "summary:Q1" in memory.summary


def test_memory_uses_latest_rollup_instead_of_appending_old_summary_again():
    memory = ConversationMemory(RollingFakeLLM(), max_recent_turns=1)
    memory.record_turn("Q1", "A1", ["204_ru.docx"])
    memory.record_turn("Q2", "A2", ["600_ru.docx"])
    memory.record_turn("Q3", "A3", [])

    assert memory.summary == "rolled:rolled:none->Q1->Q2"


def test_memory_fallback_keeps_existing_summary_when_llm_summary_fails():
    memory = ConversationMemory(FailingLLM(), max_recent_turns=1)
    memory.summary = "previous summary"

    updated = memory._summarize_overflow([Turn(user="Q2", assistant="A2", sources=["204_ru.docx"])])

    assert updated.startswith("previous summary")
    assert "User asked about Q2" in updated
