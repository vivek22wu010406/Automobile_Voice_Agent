"""Stage B tests: barge-in partial spoken history commit, orphaned tool_use prevention, and follow-up context tracking."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from backend.agent.orchestrator import AgentOrchestrator, TurnInterruptionTracker
from backend.agent.tools import DealershipToolRunner
from backend.config.settings import Settings
from backend.database.repository import DealershipRepository
from backend.integrations.claude_client import ClaudeClient, ClaudeStreamEvent
from backend.services.session_manager import InMemorySessionManager


@dataclass
class FakeTextBlock:
    type: str = "text"
    text: str = ""


@dataclass
class FakeToolUseBlock:
    type: str = "tool_use"
    id: str = ""
    name: str = ""
    input: dict[str, Any] = field(default_factory=dict)


@dataclass
class FakeUsage:
    input_tokens: int = 100
    output_tokens: int = 40


@dataclass
class FakeMessage:
    content: list[Any]
    stop_reason: str
    usage: FakeUsage = field(default_factory=FakeUsage)


class InspectingStreamingClaude(ClaudeClient):
    def __init__(self, settings: Settings, turns: list[list[Any]]) -> None:
        super().__init__(settings)
        self._turns = list(turns)
        self.calls = 0
        self.seen_system_prompts: list[str] = []
        self.seen_messages: list[list[dict[str, Any]]] = []

    async def stream_message(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[ClaudeStreamEvent]:
        idx = self.calls
        self.calls += 1
        self.seen_system_prompts.append(system_prompt)
        self.seen_messages.append([dict(m) for m in messages])
        for item in self._turns[idx]:
            if isinstance(item, float):
                await asyncio.sleep(item)
                continue
            await asyncio.sleep(0)
            yield item


def make_settings() -> Settings:
    return Settings(ANTHROPIC_API_KEY="sk-ant-test", ACK_PREWARM_ON_STARTUP=False)


def assert_valid_anthropic_history(messages: list[dict[str, Any]]) -> None:
    """Verify Anthropic's strict role alternation and tool_use <-> tool_result pairing invariant."""
    for i, msg in enumerate(messages):
        expected_role = "user" if i % 2 == 0 else "assistant"
        assert msg["role"] == expected_role, f"Role mismatch at index {i}: {messages}"
        content = msg["content"]
        if msg["role"] == "assistant" and isinstance(content, list):
            tool_uses = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
            if tool_uses:
                assert i + 1 < len(messages), "Orphaned tool_use at end of history!"
                nxt = messages[i + 1]["content"]
                assert isinstance(nxt, list)
                res_ids = {b["tool_use_id"] for b in nxt if isinstance(b, dict) and b.get("type") == "tool_result"}
                assert all(tu["id"] in res_ids for tu in tool_uses)


async def test_mid_speech_barge_in_commits_only_heard_sentences_and_preserves_followup_context() -> None:
    settings = make_settings()
    sessions = InMemorySessionManager()
    runner = DealershipToolRunner(DealershipRepository())

    turns = [
        # Turn 1, iter 1: tool call for Hyundai Creta
        [
            ClaudeStreamEvent(kind="text", text="Unverified preamble that must be stripped. "),
            ClaudeStreamEvent(kind="tool_use_start", tool_name="check_vehicle_availability"),
            ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(
                    stop_reason="tool_use",
                    content=[
                        FakeTextBlock(text="Unverified preamble that must be stripped. "),
                        FakeToolUseBlock(id="t1", name="check_vehicle_availability", input={"model_name": "Creta", "brand": "Hyundai"}),
                    ],
                ),
                ttft_ms=50.0,
                total_ms=100.0,
            ),
        ],
        # Turn 1, iter 2: emits Sentence 0 and Sentence 1, then hangs while customer interrupts after hearing only Sentence 0
        [
            ClaudeStreamEvent(kind="text", text="Yes, we have the Hyundai Creta in Atlas White in stock. "),
            ClaudeStreamEvent(kind="text", text="The SX Petrol IVT has two units ready right now. "),
            5.0,  # customer barges in during this pause before message_complete!
        ],
        # Turn 2 (short follow-up after barge-in): "What about black?"
        [
            ClaudeStreamEvent(kind="text", text="Yes, Abyss Black is also in stock across the E, EX, SX, and SX(O) Petrol Creta variants."),
            ClaudeStreamEvent(
                kind="message_complete",
                message=FakeMessage(
                    stop_reason="end_turn",
                    content=[
                        FakeTextBlock(
                            text="Yes, Abyss Black is also in stock across the E, EX, SX, and SX(O) Petrol Creta variants."
                        )
                    ],
                ),
                ttft_ms=40.0,
                total_ms=90.0,
            ),
        ],
    ]

    claude = InspectingStreamingClaude(settings, turns)
    orchestrator = AgentOrchestrator(settings=settings, claude_client=claude, session_manager=sessions, tool_runner=runner)

    session = await sessions.create_session(session_id="duplex-1")
    tracker = TurnInterruptionTracker()
    emitted: list[str] = []

    async def run_turn_1() -> None:
        async for ev in orchestrator.process_message_stream(
            "Do you have a white Hyundai Creta?",
            session_id=session.session_id,
            interruption_tracker=tracker,
        ):
            if ev["type"] == "speakable":
                emitted.append(ev["text"])

    task = asyncio.create_task(run_turn_1())
    # Wait until 2 sentences have been emitted by Claude, then simulate browser barge-in where only sentence 0 played!
    while len(emitted) < 2:
        await asyncio.sleep(0.01)

    tracker.mark_barge_in(played_indices=[0])
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Verify history integrity and partial spoken commit
    stored = await sessions.get_session("duplex-1")
    assert stored is not None
    assert stored.turn_count == 1
    assert_valid_anthropic_history(stored.messages)

    last_asst_text = stored.messages[-1]["content"][0]["text"]
    assert "Atlas White in stock." in last_asst_text
    assert "SX Petrol IVT" not in last_asst_text  # Sentence 1 wasn't played, so not committed as heard!
    assert last_asst_text.endswith("[interrupted by customer]")
    assert stored.metadata["active_context"]["model_name"] == "Creta"
    assert stored.metadata["active_context"]["brand"] == "Hyundai"

    # Now customer asks short follow-up: "What about black?"
    turn2_events = [
        ev
        async for ev in orchestrator.process_message_stream(
            "What about black?",
            session_id="duplex-1",
        )
    ]
    final2 = next(e for e in turn2_events if e["type"] == "final")
    assert "Abyss Black" in final2["reply_text"]
    assert "ACTIVE CONVERSATION CONTEXT" in claude.seen_system_prompts[-1]
    assert '"model_name": "Creta"' in claude.seen_system_prompts[-1]
    assert stored.metadata["active_context"]["color"] == "black"
    assert_valid_anthropic_history(stored.messages)


async def test_barge_in_before_any_spoken_audio_rolls_back_cleanly() -> None:
    settings = make_settings()
    sessions = InMemorySessionManager()
    runner = DealershipToolRunner(DealershipRepository())

    turns = [
        [
            ClaudeStreamEvent(kind="tool_use_start", tool_name="check_vehicle_availability"),
            5.0,  # cancelled mid-Iteration 1 before any sentence is emitted
        ]
    ]
    claude = InspectingStreamingClaude(settings, turns)
    orchestrator = AgentOrchestrator(settings=settings, claude_client=claude, session_manager=sessions, tool_runner=runner)

    session = await sessions.create_session(session_id="duplex-rollback")
    tracker = TurnInterruptionTracker()

    async def run_aborted() -> None:
        async for _ in orchestrator.process_message_stream(
            "Do you have white—",
            session_id=session.session_id,
            interruption_tracker=tracker,
        ):
            pass

    task = asyncio.create_task(run_aborted())
    await asyncio.sleep(0.03)
    tracker.mark_barge_in(played_indices=[])
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    stored = await sessions.get_session("duplex-rollback")
    assert stored is not None
    assert stored.messages == []
    assert stored.turn_count == 0
