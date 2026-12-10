"""Central agent orchestrator coordinating Claude, session memory, and tools."""

import asyncio
from collections.abc import AsyncIterator
import json
import logging
import time
from typing import Any, Protocol

from pydantic import BaseModel, Field

from backend.agent.prompts import build_dealership_system_prompt
from backend.agent.sentence_chunker import SentenceChunker
from backend.config.logging_utils import mask_sensitive_text, sanitize_for_log
from backend.config.settings import Settings
from backend.integrations.claude_client import ClaudeClient, LLMError
from backend.services.session_manager import (
    BaseSessionManager,
    ConversationSession,
    SessionEndedError,
)

logger = logging.getLogger(__name__)


class ToolRunner(Protocol):
    """Protocol decoupling tool definitions/execution from the core orchestrator."""

    @property
    def tool_definitions(self) -> list[dict[str, Any]]:
        """Return Anthropic tool schema definitions."""

    async def execute(self, tool_name: str, tool_input: dict[str, Any], session_id: str) -> str:
        """Execute a tool call and return a JSON string result."""


class AgentTurnResult(BaseModel):
    """Structured output produced by AgentOrchestrator for a single customer turn."""

    session_id: str
    reply_text: str
    tools_used: list[str] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    turn_count: int
    status: str


class TurnInterruptionTracker:
    """Tracks which streamed sentences actually played before a customer barge-in.

    When `commit_on_cancel` is True and at least one sentence was spoken before cancellation,
    `AgentOrchestrator.process_message_stream()` commits the user utterance, any completed
    `(tool_use, tool_result)` pairs, and only the sentences the customer actually heard
    (suffixed with `[interrupted by customer]`), preserving context without leaving orphaned
    `tool_use` blocks in `session.messages`.
    """

    def __init__(self, commit_on_cancel: bool = False) -> None:
        self.commit_on_cancel = commit_on_cancel
        self.emitted_sentences: list[str] = []
        self.played_indices: set[int] | None = None

    def record_emitted(self, sentence: str) -> int:
        idx = len(self.emitted_sentences)
        self.emitted_sentences.append(sentence)
        return idx

    def mark_barge_in(self, played_indices: list[int] | set[int] | None = None) -> None:
        """Mark that the customer interrupted this turn and optionally specify which sentence indices played."""
        self.commit_on_cancel = True
        if played_indices is not None:
            self.played_indices = {int(i) for i in played_indices}

    def spoken_sentences(self) -> list[str]:
        if not self.emitted_sentences:
            return []
        if self.played_indices is None:
            return list(self.emitted_sentences)
        return [s for i, s in enumerate(self.emitted_sentences) if i in self.played_indices]


_CONTEXT_FIELDS = (
    "brand",
    "model_name",
    "variant_name",
    "category",
    "fuel_type",
    "transmission",
    "max_price_inr",
    "preferred_date",
    "preferred_time",
)

_COLOR_KEYWORDS = (
    "Atlas White",
    "Abyss Black",
    "Titan Grey",
    "Ranger Khaki",
    "Robust Emerald",
    "Fiery Red",
    "Fearless Purple",
    "Pristine White",
    "Daytona Grey",
    "Nexa Blue",
    "Arctic White",
    "Grandeur Grey",
    "Opulent Red",
    "white",
    "black",
    "grey",
    "gray",
    "red",
    "blue",
    "green",
    "purple",
    "khaki",
)


class AgentOrchestrator:
    """Orchestrates multi-turn dealership conversations and tool execution loops."""

    def __init__(
        self,
        settings: Settings,
        claude_client: ClaudeClient,
        session_manager: BaseSessionManager,
        tool_runner: ToolRunner | None = None,
    ) -> None:
        self._settings = settings
        self._claude = claude_client
        self._sessions = session_manager
        self._tool_runner = tool_runner
        self._system_prompt = build_dealership_system_prompt(
            dealership_name=settings.dealership_name,
            dealership_city=settings.dealership_city,
        )

    def _build_turn_system_prompt(self, session: ConversationSession) -> str:
        ctx = session.metadata.get("active_context")
        if not ctx:
            return self._system_prompt
        ctx_json = json.dumps(ctx, ensure_ascii=False)
        return (
            f"{self._system_prompt}\n\n"
            "ACTIVE CONVERSATION CONTEXT (use this to resolve short follow-ups like "
            "'what about black?', 'what about automatic?', or 'under 15 lakhs' unless the customer switches vehicles):\n"
            f"{ctx_json}"
        )

    @staticmethod
    def _update_active_context(
        session: ConversationSession,
        user_message: str,
        tool_calls: list[dict[str, Any]],
    ) -> None:
        ctx: dict[str, Any] = dict(session.metadata.get("active_context") or {})
        prev_model = ctx.get("model_name")
        for call in tool_calls:
            inp = call.get("input") or {}
            new_model = inp.get("model_name")
            if new_model and prev_model and str(new_model).lower() != str(prev_model).lower():
                # Switched to a different vehicle model: clear stale variant/color filters.
                ctx.pop("variant_name", None)
                ctx.pop("color", None)
                prev_model = new_model
            for field_name in _CONTEXT_FIELDS:
                val = inp.get(field_name)
                if val is not None and val != "":
                    ctx[field_name] = val

        lower_msg = user_message.lower()
        for color in _COLOR_KEYWORDS:
            if color.lower() in lower_msg:
                ctx["color"] = color
                break

        if ctx:
            session.metadata["active_context"] = ctx

    def _commit_interrupted_turn(
        self,
        session: ConversationSession,
        snapshot_len: int,
        user_message: str,
        spoken_sentences: list[str],
        tool_calls: list[dict[str, Any]],
    ) -> None:
        """Commit only verified tool pairs and actually heard speech on barge-in."""
        added = list(session.messages[snapshot_len:])
        del session.messages[snapshot_len:]

        self._sessions.append_message(session, "user", user_message)

        # Preserve only complete (assistant tool_use -> user tool_result) pairs.
        idx = 1
        while idx + 1 < len(added):
            asst_msg = added[idx]
            user_res = added[idx + 1]
            asst_content = asst_msg.get("content")
            user_content = user_res.get("content")
            if (
                asst_msg.get("role") == "assistant"
                and isinstance(asst_content, list)
                and user_res.get("role") == "user"
                and isinstance(user_content, list)
            ):
                tool_uses = [b for b in asst_content if isinstance(b, dict) and b.get("type") == "tool_use"]
                result_ids = {
                    b.get("tool_use_id")
                    for b in user_content
                    if isinstance(b, dict) and b.get("type") == "tool_result"
                }
                if tool_uses and all(b.get("id") in result_ids for b in tool_uses):
                    self._sessions.append_message(session, "assistant", tool_uses)
                    self._sessions.append_message(session, "user", user_content)
                    idx += 2
                    continue
            idx += 1

        spoken_text = f"{' '.join(spoken_sentences).strip()} [interrupted by customer]"
        self._sessions.append_message(
            session,
            "assistant",
            [{"type": "text", "text": spoken_text}],
        )
        session.turn_count += 1
        self._update_active_context(session, user_message, tool_calls)
        logger.info(
            "[AGENT_INTERRUPTED_COMMIT] session=%s turn=%d spoken_sentences=%d text=\"%s\"",
            session.session_id,
            session.turn_count,
            len(spoken_sentences),
            mask_sensitive_text(spoken_text),
        )

    async def process_message(
        self,
        message: str,
        session_id: str | None = None,
    ) -> AgentTurnResult:
        """Process one customer message in a session, executing any requested tools."""
        clean_message = message.strip()
        if not clean_message:
            raise ValueError("Customer message cannot be empty.")

        turn_started = time.perf_counter()
        session, session_lock = await self._sessions.get_or_create_session(session_id)

        async with session_lock:
            if session.status == "ended":
                logger.warning("[AGENT_REJECTED] session=%s reason=session_ended", session.session_id)
                raise SessionEndedError(f"Session '{session.session_id}' has already ended.")

            logger.info(
                "[AGENT_INPUT] session=%s turn=%d message=\"%s\"",
                session.session_id,
                session.turn_count + 1,
                mask_sensitive_text(clean_message),
            )

            snapshot_len = len(session.messages)
            self._sessions.append_message(session, "user", clean_message)
            tools_used: list[str] = []
            tool_calls: list[dict[str, Any]] = []

            try:
                reply_text = await self._run_tool_loop(session, tools_used, tool_calls)
                session.turn_count += 1
                self._update_active_context(session, clean_message, tool_calls)
            except LLMError as exc:
                logger.error(
                    "[AGENT_ERROR] session=%s status=rolled_back error_type=%s detail=%s",
                    session.session_id,
                    type(exc).__name__,
                    mask_sensitive_text(str(exc)),
                )
                self._sessions.rollback_to(session, snapshot_len)
                raise
            except Exception as exc:
                logger.exception(
                    "[AGENT_ERROR] session=%s status=rolled_back unexpected_error=%s",
                    session.session_id,
                    type(exc).__name__,
                )
                self._sessions.rollback_to(session, snapshot_len)
                raise

            elapsed_ms = (time.perf_counter() - turn_started) * 1000
            logger.info(
                "[AGENT_RESPONSE] session=%s turn=%d tools_used=%s elapsed_ms=%.1f reply=\"%s\"",
                session.session_id,
                session.turn_count,
                tools_used,
                elapsed_ms,
                mask_sensitive_text(reply_text),
            )

            return AgentTurnResult(
                session_id=session.session_id,
                reply_text=reply_text,
                tools_used=tools_used,
                tool_calls=tool_calls,
                turn_count=session.turn_count,
                status=session.status,
            )

    async def process_message_stream(
        self,
        message: str,
        session_id: str | None = None,
        interruption_tracker: TurnInterruptionTracker | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Streaming variant of process_message().

        Yields events as they happen:
          {"type": "claude_first_token", "iteration", "ms"}
          {"type": "tool_start", "names": [...], "ms"}
          {"type": "tool_done", "timings": [...], "ms"}
          {"type": "speakable", "text": sentence, "ms"}   <- safe to send to TTS
          {"type": "final", ...AgentTurnResult fields..., "metrics": {...}}

        Accuracy gate: text Claude writes in an iteration that ends in a tool call (or before any
        tool has run this turn) is never spoken, because it is not grounded in verified tool
        results. Text written after tool results arrive is streamed sentence-by-sentence. A reply
        that needs no tools is released once Claude confirms it made no tool call.
        """
        clean_message = message.strip()
        if not clean_message:
            raise ValueError("Customer message cannot be empty.")

        turn_started = time.perf_counter()
        session, session_lock = await self._sessions.get_or_create_session(session_id)

        async with session_lock:
            if session.status == "ended":
                logger.warning("[AGENT_REJECTED] session=%s reason=session_ended", session.session_id)
                raise SessionEndedError(f"Session '{session.session_id}' has already ended.")

            logger.info(
                "[AGENT_INPUT] session=%s turn=%d mode=stream message=\"%s\"",
                session.session_id,
                session.turn_count + 1,
                mask_sensitive_text(clean_message),
            )

            snapshot_len = len(session.messages)
            self._sessions.append_message(session, "user", clean_message)
            state: dict[str, Any] = {
                "tools_used": [],
                "tool_calls": [],
                "spoken": [],
                "claude_iterations": [],
                "tools": [],
                "discarded_preamble_chars": 0,
            }
            completed = False

            try:
                async for event in self._run_streaming_loop(session, turn_started, state, interruption_tracker):
                    yield event

                session.turn_count += 1
                self._update_active_context(session, clean_message, state["tool_calls"])
                completed = True
                reply_text = " ".join(state["spoken"])
                logger.info(
                    "[AGENT_RESPONSE] session=%s turn=%d mode=stream tools_used=%s elapsed_ms=%.1f reply=\"%s\"",
                    session.session_id,
                    session.turn_count,
                    state["tools_used"],
                    (time.perf_counter() - turn_started) * 1000,
                    mask_sensitive_text(reply_text),
                )
                yield {
                    "type": "final",
                    "session_id": session.session_id,
                    "reply_text": reply_text,
                    "tools_used": state["tools_used"],
                    "tool_calls": state["tool_calls"],
                    "turn_count": session.turn_count,
                    "status": session.status,
                    "metrics": {
                        "claude_iterations": state["claude_iterations"],
                        "tools": state["tools"],
                        "discarded_preamble_chars": state["discarded_preamble_chars"],
                        "agent_total_ms": round((time.perf_counter() - turn_started) * 1000, 1),
                    },
                }
            except BaseException as exc:
                if not completed:
                    if isinstance(exc, LLMError):
                        logger.error(
                            "[AGENT_ERROR] session=%s status=rolled_back error_type=%s detail=%s",
                            session.session_id,
                            type(exc).__name__,
                            mask_sensitive_text(str(exc)),
                        )
                    elif isinstance(exc, Exception):
                        logger.exception(
                            "[AGENT_ERROR] session=%s status=rolled_back unexpected_error=%s",
                            session.session_id,
                            type(exc).__name__,
                        )
                    else:
                        heard = interruption_tracker.spoken_sentences() if (
                            interruption_tracker is not None and interruption_tracker.commit_on_cancel
                        ) else []
                        if heard:
                            self._commit_interrupted_turn(
                                session=session,
                                snapshot_len=snapshot_len,
                                user_message=clean_message,
                                spoken_sentences=heard,
                                tool_calls=state["tool_calls"],
                            )
                        else:
                            logger.warning("[AGENT_CANCELLED] session=%s status=rolled_back", session.session_id)
                            self._sessions.rollback_to(session, snapshot_len)
                        raise
                    self._sessions.rollback_to(session, snapshot_len)
                raise

    async def _run_streaming_loop(
        self,
        session: ConversationSession,
        turn_started: float,
        state: dict[str, Any],
        interruption_tracker: TurnInterruptionTracker | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        tool_definitions = self._tool_runner.tool_definitions if self._tool_runner is not None else None
        tools_executed_this_turn = False
        turn_system_prompt = self._build_turn_system_prompt(session)

        def since_turn() -> float:
            return round((time.perf_counter() - turn_started) * 1000, 1)

        def speak(sentence: str) -> dict[str, Any]:
            idx = len(state["spoken"])
            state["spoken"].append(sentence)
            if interruption_tracker is not None:
                interruption_tracker.record_emitted(sentence)
            return {"type": "speakable", "index": idx, "text": sentence, "ms": since_turn()}

        for iteration in range(self._settings.max_tool_iterations):
            logger.info(
                "[AGENT_LOOP] session=%s iteration=%d/%d mode=stream history_messages=%d",
                session.session_id,
                iteration + 1,
                self._settings.max_tool_iterations,
                len(session.messages),
            )
            speak_live = tools_executed_this_turn
            chunker = SentenceChunker()
            held_text: list[str] = []
            tool_started = False
            first_token_seen = False
            final_message: Any = None
            iteration_info: dict[str, Any] = {"iteration": iteration + 1, "started_ms": since_turn()}

            async for ev in self._claude.stream_message(
                system_prompt=turn_system_prompt,
                messages=session.messages,
                tools=tool_definitions,
            ):
                if ev.kind in ("text", "tool_use_start") and not first_token_seen:
                    first_token_seen = True
                    iteration_info["first_token_ms"] = since_turn()
                    yield {"type": "claude_first_token", "iteration": iteration + 1, "ms": since_turn()}

                if ev.kind == "text":
                    if speak_live and not tool_started:
                        for sentence in chunker.feed(ev.text):
                            yield speak(sentence)
                    else:
                        held_text.append(ev.text)
                elif ev.kind == "tool_use_start":
                    tool_started = True
                elif ev.kind == "message_complete":
                    final_message = ev.message
                    usage = getattr(final_message, "usage", None)
                    iteration_info.update(
                        {
                            "ttft_ms": ev.ttft_ms,
                            "call_ms": ev.total_ms,
                            "stop_reason": getattr(final_message, "stop_reason", None),
                            "input_tokens": getattr(usage, "input_tokens", None),
                            "output_tokens": getattr(usage, "output_tokens", None),
                        }
                    )

            if final_message is None:
                raise LLMError("Claude stream ended without a final message.")
            state["claude_iterations"].append(iteration_info)

            serialized_blocks = self._claude.serialize_content_blocks(final_message.content)
            self._sessions.append_message(session, "assistant", serialized_blocks)
            tool_use_blocks = [b for b in serialized_blocks if b.get("type") == "tool_use"]

            if final_message.stop_reason != "tool_use" or not tool_use_blocks:
                logger.info(
                    "[AGENT_DECISION] session=%s action=final_text_reply mode=stream stop_reason=%s",
                    session.session_id,
                    final_message.stop_reason,
                )
                if speak_live:
                    rest = chunker.flush()
                    if rest:
                        yield speak(rest)
                else:
                    # No tool call this turn: the reply is now confirmed not to need dealership data.
                    release = SentenceChunker()
                    sentences = release.feed("".join(held_text))
                    tail = release.flush()
                    for sentence in sentences + ([tail] if tail else []):
                        yield speak(sentence)
                if not state["spoken"]:
                    yield speak("I apologize, I could not generate a response just now. Could you please repeat that?")
                return

            # Tool call path: never speak unverified pre-tool text.
            if speak_live:
                rest = chunker.flush()  # grounded in earlier tool results this turn
                if rest:
                    yield speak(rest)
            discarded = "".join(held_text).strip()
            if discarded:
                state["discarded_preamble_chars"] += len(discarded)
                logger.info(
                    "[AGENT_GATE] session=%s iteration=%d discarded_unverified_text_chars=%d",
                    session.session_id,
                    iteration + 1,
                    len(discarded),
                )

            logger.info(
                "[TOOL_SELECTED] session=%s iteration=%d tools=%s",
                session.session_id,
                iteration + 1,
                json.dumps(
                    [{"name": b["name"], "input": sanitize_for_log(b.get("input", {}))} for b in tool_use_blocks],
                    ensure_ascii=False,
                ),
            )
            yield {"type": "tool_start", "names": [b["name"] for b in tool_use_blocks], "ms": since_turn()}
            tool_results, timings = await self._execute_tool_batch(
                tool_use_blocks=tool_use_blocks,
                session_id=session.session_id,
                tools_used=state["tools_used"],
                tool_calls=state["tool_calls"],
            )
            state["tools"].extend(timings)
            yield {"type": "tool_done", "timings": timings, "ms": since_turn()}
            self._sessions.append_message(session, "user", tool_results)
            tools_executed_this_turn = True

        logger.warning(
            "[AGENT_LOOP_LIMIT] session=%s max_iterations=%d mode=stream",
            session.session_id,
            self._settings.max_tool_iterations,
        )
        yield speak(
            "I am sorry, it is taking me longer than expected to look up those details. "
            "Could you please rephrase your question?"
        )

    async def _run_tool_loop(
        self,
        session: ConversationSession,
        tools_used: list[str],
        tool_calls: list[dict[str, Any]],
    ) -> str:
        """Iteratively invoke Claude and execute requested tools until a text reply is ready."""
        tool_definitions = self._tool_runner.tool_definitions if self._tool_runner is not None else None
        turn_system_prompt = self._build_turn_system_prompt(session)

        for iteration in range(self._settings.max_tool_iterations):
            logger.info(
                "[AGENT_LOOP] session=%s iteration=%d/%d history_messages=%d",
                session.session_id,
                iteration + 1,
                self._settings.max_tool_iterations,
                len(session.messages),
            )

            response = await self._claude.create_message(
                system_prompt=turn_system_prompt,
                messages=session.messages,
                tools=tool_definitions,
            )

            serialized_blocks = self._claude.serialize_content_blocks(response.content)
            self._sessions.append_message(session, "assistant", serialized_blocks)

            tool_use_blocks = [b for b in serialized_blocks if b.get("type") == "tool_use"]
            if response.stop_reason != "tool_use" or not tool_use_blocks:
                logger.info(
                    "[AGENT_DECISION] session=%s action=final_text_reply stop_reason=%s",
                    session.session_id,
                    response.stop_reason,
                )
                return self._extract_text(serialized_blocks)

            selected = [
                {"name": b["name"], "input": sanitize_for_log(b.get("input", {}))}
                for b in tool_use_blocks
            ]
            logger.info(
                "[TOOL_SELECTED] session=%s iteration=%d tools=%s",
                session.session_id,
                iteration + 1,
                json.dumps(selected, ensure_ascii=False),
            )

            tool_results, _timings = await self._execute_tool_batch(
                tool_use_blocks=tool_use_blocks,
                session_id=session.session_id,
                tools_used=tools_used,
                tool_calls=tool_calls,
            )

            self._sessions.append_message(session, "user", tool_results)

        logger.warning(
            "[AGENT_LOOP_LIMIT] session=%s max_iterations=%d",
            session.session_id,
            self._settings.max_tool_iterations,
        )
        return (
            "I am sorry, it is taking me longer than expected to look up those details. "
            "Could you please rephrase your question?"
        )

    async def _execute_tool_batch(
        self,
        tool_use_blocks: list[dict[str, Any]],
        session_id: str,
        tools_used: list[str],
        tool_calls: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Execute all tool_use blocks from ONE Claude response.

        Tools requested together in a single response are independent by construction (Claude
        cannot see one result before requesting the next), so read-only tools run concurrently.
        Tools listed in `ToolRunner.sequential_tools` (state-changing, e.g. bookings) run one at a
        time after the reads. Dependent steps happen across Claude iterations and stay sequential.
        Results are returned in the original tool_use order, as Anthropic requires.
        """
        sequential_names: frozenset[str] = frozenset(
            getattr(self._tool_runner, "sequential_tools", frozenset()) if self._tool_runner else frozenset()
        )
        outputs: dict[int, str] = {}
        timings: list[dict[str, Any]] = []

        async def run_one(index: int, block: dict[str, Any]) -> None:
            started = time.perf_counter()
            outputs[index] = await self._execute_tool_safely(
                tool_name=block["name"],
                tool_input=block.get("input") or {},
                session_id=session_id,
            )
            timings.append(
                {
                    "name": block["name"],
                    "ms": round((time.perf_counter() - started) * 1000, 2),
                    "mode": "sequential" if block["name"] in sequential_names else "parallel",
                }
            )

        parallel = [(i, b) for i, b in enumerate(tool_use_blocks) if b["name"] not in sequential_names]
        sequential = [(i, b) for i, b in enumerate(tool_use_blocks) if b["name"] in sequential_names]

        batch_started = time.perf_counter()
        if parallel:
            await asyncio.gather(*(run_one(i, b) for i, b in parallel))
        for i, b in sequential:
            await run_one(i, b)

        logger.info(
            "[TOOL_BATCH] session=%s parallel=%d sequential=%d batch_ms=%.2f",
            session_id,
            len(parallel),
            len(sequential),
            (time.perf_counter() - batch_started) * 1000,
        )

        tool_results: list[dict[str, Any]] = []
        for i, block in enumerate(tool_use_blocks):
            tools_used.append(block["name"])
            tool_calls.append({"name": block["name"], "input": sanitize_for_log(block.get("input") or {})})
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": outputs[i],
                }
            )
        return tool_results, timings

    async def _execute_tool_safely(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        session_id: str,
    ) -> str:
        """Execute a tool via ToolRunner, returning a JSON error payload if execution fails."""
        if self._tool_runner is None:
            return json.dumps({"success": False, "error": f"No tool runner configured to execute '{tool_name}'."})

        try:
            return await self._tool_runner.execute(
                tool_name=tool_name,
                tool_input=tool_input,
                session_id=session_id,
            )
        except Exception as exc:
            logger.exception("[TOOL_RUNNER_ERROR] session=%s tool=%s", session_id, tool_name)
            return json.dumps({"success": False, "error": f"Tool execution error: {exc}"}, ensure_ascii=False)

    @staticmethod
    def _extract_text(blocks: list[dict[str, Any]]) -> str:
        parts = [b["text"].strip() for b in blocks if b.get("type") == "text" and b.get("text", "").strip()]
        if parts:
            return "\n".join(parts)
        return "I apologize, I could not generate a response just now. Could you please repeat that?"
