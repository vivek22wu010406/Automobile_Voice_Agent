"""Central agent orchestrator coordinating Claude, session memory, and tools."""

import asyncio
from collections.abc import AsyncIterator, Callable
import copy
from dataclasses import dataclass
import inspect
import json
import logging
import re
import time
from typing import Any, Protocol
import uuid

from pydantic import BaseModel, Field

from backend.agent.fact_check import FactCorpus, unsupported_claims
from backend.agent.language import customer_language, is_english_aside, is_only_english, marked_language, reply_language_note, to_english_digits
from backend.agent import booking, phone_turns
from backend.agent.prompts import build_dealership_system_prompt, build_greeting_note
from backend.agent.sentence_chunker import SentenceChunker
from backend.agent.tools import spoken_digits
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


@dataclass
class CommittedTurn:
    """What a finished turn wrote to history, so it can be corrected once playback is known."""

    session: ConversationSession
    first_message: dict[str, Any]  # the customer's message: located by identity, as history may be trimmed
    turn_count_before: int
    metadata_before: dict[str, Any]
    transcript_ref: Any = None


class TurnInterruptionTracker:
    """Tracks which streamed sentences actually played before a customer barge-in.

    A reply is written and synthesized much faster than it plays, so most interruptions arrive after
    the turn was committed. `committed` then lets `AgentOrchestrator.apply_heard()` correct it.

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
        self.last_fraction: float | None = None  # share of the last played sentence that was heard
        self.committed: CommittedTurn | None = None

    def record_emitted(self, sentence: str) -> int:
        idx = len(self.emitted_sentences)
        self.emitted_sentences.append(sentence)
        return idx

    def mark_barge_in(
        self, played_indices: list[int] | set[int] | None = None, last_fraction: float | None = None
    ) -> None:
        """Mark that the customer interrupted this turn and optionally specify which sentence indices played."""
        self.commit_on_cancel = True
        if played_indices is not None:
            self.played_indices = {int(i) for i in played_indices}
            self.last_fraction = last_fraction

    def spoken_sentences(self) -> list[str]:
        if not self.emitted_sentences:
            return []
        if self.played_indices is None:
            return list(self.emitted_sentences)
        heard = [s for i, s in enumerate(self.emitted_sentences) if i in self.played_indices]
        if heard and self.last_fraction is not None and self.last_fraction < 1:
            # Speech runs at a steady pace, so the share of time played gives the words heard.
            words = heard.pop().split()
            cut = " ".join(words[: int(len(words) * max(0.0, self.last_fraction))])
            if cut:
                heard.append(cut.rstrip(".,;:!?") + "...")
        return heard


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

# Filters that describe one particular vehicle. When the customer moves to another model they are
# dropped, unless the customer gave them as a general preference (a search filter, e.g. "automatic SUVs
# under 12 lakh"). Budget and test-drive date/time always carry over.
_MODEL_SPECIFIC_FIELDS = ("variant_name", "fuel_type", "transmission", "category", "color")
# Lookups a short follow-up ("what about the diesel?") may repeat for the vehicle in focus.
_FOLLOWUP_LOOKUPS = frozenset(
    {"get_vehicle_price", "get_vehicle_details", "check_vehicle_availability", "compare_vehicles", "search_vehicles"}
)

# Sentences that state dealership facts. Before any tool result is in this turn, such a sentence is
# held back until Claude's response is known not to need a lookup: it may otherwise be a guess.
# Plain digits are NOT facts on their own (reading back the caller's phone number must stay fast).
_FACT_PATTERN = re.compile(
    r"(₹|\brs\.?\s*\d|\brupees?\b|\blakhs?\b|\blacs?\b|\bcrores?\b|\bthousand\b|\bkmpl\b|\bkm\b|\bbhp\b|\bcc\b|"
    r"\bkwh\b|\bnm\b|mileage|price|cost|on-road|ex-showroom|airbag|in stock|out of stock|waiting|discount|offer|"
    r"\bemi\b|variant|automatic|manual|petrol|diesel|\bcng\b|electric|turbo|sunroof|feature|colou?r|engine|"
    r"seat|boot|safety|rating|warranty|available|availability|stock|range|power|torque|cheaper|costlier|"
    r"लाख|రూ|లక్ష|కిలోమీటర్|कीमत|ధర)",
    re.IGNORECASE,
)

# Self-directed notes that low-effort models occasionally write as text ("Save first, then reply.",
# "Saving that now."). They must never be spoken; a response containing one gets a second call.
_META_PATTERN = re.compile(
    r"(^\s*(?:saving|save|storing|recording|noting)\b|\b(?:save|store|record)\s+(?:it\s+|that\s+|this\s+)?(?:first|now|then)\b|"
    r"\bthen\s+(?:reply|respond|ask\s+for)\b|\bcall(?:ing)?\s+(?:the\s+)?(?:save_customer_details|tool)\b|save_customer_details|"
    r"^\W*reply\s+(?:in\s+\w+|language\b)|\bi(?:['’]ll|\s+will|\s+need\s+to|\s+should)\s+(?:save|store|mark)\b[^.?!]*\bnumber\b|^\W*(?:the\s+)?customer\s+(?:switched|gave|said|asked|wants)\b|\bnext\s+missing\s+detail\b|"
    r"^\W*actually,?\s+let\s+me\s+correct\s+that\b)",
    re.IGNORECASE,
)

# Claude writing about the customer or its own instructions instead of to the customer. Never spoken, wherever it
# stands in the reply.
_ABOUT_THE_CUSTOMER = re.compile(
    r"\bthe (?:customer|caller)\b(?!\s+(?:care|service|support))|\bthe system (?:asks|says|shows|note|wants|requires|has|is)\b|"
    r"\breply language\b|\b(?:get_vehicle|save_customer|request_test|search_vehicles|check_vehicle|compare_vehicles|get_showroom)",
    re.IGNORECASE,
)
# English plans inside a Telugu or Hindi reply ("I'll read the number back before I confirm it.").
_PLAN = re.compile(
    r"\bI(?:['’]ll| will| need to| should| must| have to)\s+(?:now\s+|first\s+)?"
    r"(?:save|store|mark|record|confirm|read|reply|respond|switch|call|use|ask|check|look)\b",
    re.IGNORECASE,
)


def _is_note(sentence: str) -> bool:
    return bool(_META_PATTERN.search(sentence) or _ABOUT_THE_CUSTOMER.search(sentence))


# Remarks about our own record keeping ("I have noted your name.", "Your details are all saved."). They
# sound robotic, so they are left out of the spoken reply. Questions and test-drive requests are kept.
_SAVE_TALK_PATTERN = re.compile(
    r"^(?!.*(?:\?|test[ -]drive|request|టెస్ట్|రిక్వెస్ట్|टेस्ट|रिक्वेस्ट|अनुरोध)).*(?:"
    r"(?:సేవ్|నోట్)\s+చేస|(?:सेव|नोट)\s+कर|"
    r"\b(?:i['’]ll|i will|let me|i have|i['’]ve|i am|i['’]m)\s+(?:(?:just|now|also|all)\s+)?(?:sav(?:e|ed|ing)|not(?:e|ed|ing))\b"
    r"|\b(?:is|are|that['’]s|all|now)\s+(?:(?:all|now)\s+)?(?:saved|noted)\b"
    r"|^\W*\w+(?:\s\w+)?,?\s+noted\W*$)",
    re.IGNORECASE | re.DOTALL,
)

_NO_RECORD_REPLY = (
    "I'm sorry, I don't have that detail on record right now. A sales executive can confirm it for you."
)
_NO_RECORD_REPLIES = {
    "te": "క్షమించండి, ఆ వివరం ప్రస్తుతం నా దగ్గర లేదు. మా సేల్స్ ఎగ్జిక్యూటివ్ మీకు నిర్ధారిస్తారు.",
    "hi": "माफ़ कीजिए, यह जानकारी अभी मेरे पास नहीं है। हमारे सेल्स एग्ज़िक्यूटिव आपको इसकी पुष्टि कर देंगे।",
}


_REPEAT_REPLIES = {
    "te": "క్షమించండి, దయచేసి మళ్ళీ చెప్పగలరా?",
    "hi": "माफ़ कीजिए, क्या आप कृपया दोबारा कह सकते हैं?",
}


def _no_record_reply(session: ConversationSession) -> str:
    return _NO_RECORD_REPLIES.get(str(session.metadata.get("reply_language")), _NO_RECORD_REPLY)


# The customer has said what they want, so a confirmed number must not be followed by "How may I assist you?".
_ENQUIRY_PATTERN = re.compile(
    r"test drive|service|\bbuy\b|\bbook|\bwant\b|\bneed\b|\blooking\b|\bcars?\b|టెస్ట్|సర్వీస్|కావాలి|చెప్ప|కారు|కొనా|"
    r"टेस्ट|सर्विस|चाहिए|बताइ|कार|गाड़ी|खरीद",
    re.IGNORECASE,
)


def _lookup_succeeded(result: dict[str, Any]) -> bool:
    """True when a tool result carries data: not an error, not 'found: false'."""
    try:
        payload = json.loads(result.get("content") or "null")
    except (TypeError, ValueError):
        return False
    if not payload:
        return False  # an empty result verifies nothing
    if not isinstance(payload, dict):
        return True
    if "success" in payload:
        return payload["success"] is True
    if "found" in payload:
        return payload["found"] is True
    return "error" not in payload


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
# Whole words only: "credit", "preferred" and "hundred" contain "red" but name no colour. Paint names
# come first in the alternation so "Fiery Red" wins over plain "red".
_COLOR_PATTERN = re.compile(r"\b(" + "|".join(re.escape(c) for c in _COLOR_KEYWORDS) + r")\b", re.IGNORECASE)
_COLOR_BY_LOWER = {c.lower(): c for c in _COLOR_KEYWORDS}


# Starts the line that tells Claude how much of the recorded greeting the customer heard.
_GREETING_LINE = "\nGREETING: "
_LANGUAGE_LINE = "\nREPLY LANGUAGE: "
# The customer said "yes" to the number read back; the system recorded it and Claude continues the turn.
_NUMBER_CONFIRMED_LINE = (
    "\nMOBILE NUMBER: The customer just confirmed the number that was read back. It is correct and saved: "
    "do not read it back, count its digits or ask about it again."
)
_NOT_SAVED_LINE = "\nNOT SAVED: "
# What the agent's last question asked for (it asks name, then area or city, then the mobile number).
_ASKS_NAME = re.compile(r"\bname\b|పేరు|नाम", re.IGNORECASE)
_ASKS_AREA = re.compile(r"\barea\b|\bcity\b|locality|ప్రాంత|ఏరియా|ఊరు|నగర|సిటీ|క్షేత్ర|इलाक|क्षेत्र|शहर|एरिया", re.IGNORECASE)
_REFUSAL = re.compile(
    r"\b(?:don'?t|do not|won'?t|will not|not going to|rather not|refuse|no need)\b"
    r"|చెప్పను|ఇవ్వను|చెప్పదల|అవసరం లేదు|नहीं बता|नहीं दू|नहीं दे|नही बता|मत पूछ",
    re.IGNORECASE,
)
_FILLER_WORDS = frozenset(
    "hello hi hey yes yeah yep ok okay hmm sir madam please can you hear me am i is there anyone "
    "హలో హాయ్ అవును సరే ఓకే హా అండి हेलो हैलो हाँ हां जी ठीक ओके नमस्ते".split()
)
# Lines that belong to one turn only, so they are not part of the state being compared.
_TURN_LINES = re.compile(r"(?:^|\n)(?:GREETING|REPLY LANGUAGE|MOBILE NUMBER|NOT SAVED): ")


class AgentOrchestrator:
    """Orchestrates multi-turn dealership conversations and tool execution loops."""

    def __init__(
        self,
        settings: Settings,
        claude_client: ClaudeClient,
        session_manager: BaseSessionManager,
        tool_runner: ToolRunner | None = None,
        transcript_sink: Callable[[str, str, str, bool], Any] | None = None,
        transcript_amend: Callable[[Any, str | None], None] | None = None,
    ) -> None:
        # Called as (session_id, customer_text, agent_text, interrupted) after every committed turn.
        self._transcript_sink = transcript_sink
        # Called as (what the sink returned, text really heard or None to remove the exchange).
        self._transcript_amend = transcript_amend
        self._settings = settings
        self._claude = claude_client
        self._sessions = session_manager
        self._tool_runner = tool_runner
        catalog_names = getattr(tool_runner, "catalog_model_names", None)
        self._system_prompt = build_dealership_system_prompt(
            dealership_name=settings.dealership_name,
            dealership_city=settings.dealership_city,
            collects_customer_details=bool(getattr(tool_runner, "collects_customer_details", False)),
            model_names=catalog_names() if callable(catalog_names) else None,
        )
        # Per-turn state goes into `messages` as a system message where the model supports it, so the
        # system prompt (and with it the cached prefix) is byte-identical on every request.
        self._state_in_messages = bool(getattr(claude_client, "supports_system_messages", False))

    async def prewarm(self) -> None:
        """Write the static prompt prefix into Claude's cache before the caller's first turn (best effort)."""
        prewarm = getattr(self._claude, "prewarm", None)
        if prewarm is None:
            return
        tools = self._tool_runner.tool_definitions if self._tool_runner is not None else None
        await prewarm(self._system_prompt, tools)

    def _record_turn(self, session_id: str, customer_text: str, agent_text: str, interrupted: bool = False) -> Any:
        """Persist the exchange; a storage failure must never break a live call."""
        if self._transcript_sink is None:
            return None
        try:
            return self._transcript_sink(session_id, customer_text, agent_text, interrupted)
        except Exception:  # noqa: BLE001
            logger.exception("[TRANSCRIPT_SAVE_ERROR] session=%s", session_id)
            return None

    @property
    def silent_tools(self) -> frozenset[str]:
        """Tools that only save records, so no "let me check" filler should play for them."""
        return frozenset(getattr(self._tool_runner, "silent_tools", frozenset()))

    def _state_note(self, session: ConversationSession) -> str | None:
        """Structured conversation state: what is on record for the caller and the vehicle in focus."""
        payload: dict[str, Any] = {}
        snapshot = getattr(self._tool_runner, "customer_snapshot", None)
        if callable(snapshot):
            try:
                customer = snapshot(session.session_id)
            except Exception:  # noqa: BLE001 - state is a hint; never fail a turn over it
                logger.exception("[AGENT_STATE_ERROR] session=%s", session.session_id)
                customer = None
            if customer:
                payload["customer_on_record"] = customer
                payload["calendar"] = booking.calendar_note(booking.india_today())
        ctx = session.metadata.get("active_context")
        if ctx:
            payload["vehicle_context"] = ctx
        if not payload:
            return None
        return (
            "CONVERSATION STATE (written by the system from dealership records, not said by the customer). "
            "Do not ask again for anything listed here; use vehicle_context to resolve short follow-ups like "
            "'what about automatic?' unless the customer changes the vehicle.\n"
            + json.dumps(payload, ensure_ascii=False, sort_keys=True)
        )

    def _greeting_line(self, session: ConversationSession) -> str:
        """What the customer heard of the welcome greeting; only the first reply depends on it."""
        if session.turn_count > 0:
            return ""
        state = session.greeting
        return _GREETING_LINE + build_greeting_note(state.heard, state.heard_text, self._settings.dealership_name)

    def _language_line(self, session: ConversationSession) -> str:
        """Names the language to reply in. Claude otherwise tends to stay in the language of its last replies."""
        last = session.messages[-1] if session.messages else None
        if last is None or last.get("role") != "user" or not isinstance(last.get("content"), str):
            return ""
        previous = session.metadata.get("reply_language")
        language = customer_language(last["content"], previous)
        if language is None:
            return ""
        session.metadata["reply_language"] = language
        if language == "en" and previous in (None, "en"):
            return ""  # an all-English call needs no reminder
        return _LANGUAGE_LINE + reply_language_note(language, last["content"])

    @staticmethod
    def _language_after_tools(session: ConversationSession) -> list[dict[str, Any]]:
        """Repeats the reply language next to tool results. Those are in English, and Claude otherwise tends
        to finish a Telugu or Hindi reply in English after reading them."""
        language = session.metadata.get("reply_language")
        if language not in ("te", "hi"):
            return []
        said = next((m["content"] for m in reversed(session.messages)
                     if m.get("role") == "user" and isinstance(m.get("content"), str)), "")
        return [{"type": "text", "text": _LANGUAGE_LINE.strip() + " " + reply_language_note(language, said)}]

    def _not_saved_line(self, session: ConversationSession) -> str:
        """Claude thanked the customer for their name (or area) and moved on, but did not save it.

        Seen by the agent's last question: it already asks for the area while the name is not on record, or
        for the number while the area is not. Two steps, so normal turns keep their speed:
        1. a note in this turn (no extra call). Claude often saves name and area together here anyway;
        2. only if it is still missing at Claude's next turn, that turn must save first (one extra call).
        Never for a refusal, a greeting, "yes" or only a car name, and never while a number is being given.
        """
        snapshot = getattr(self._tool_runner, "customer_snapshot", None)
        if not callable(snapshot):
            return ""
        try:
            customer = snapshot(session.session_id) or {}
        except Exception:  # noqa: BLE001 - a hint only
            return ""
        needed = customer.get("still_needed") or []
        current = next((str(m["content"]) for m in reversed(session.messages)
                        if m.get("role") == "user" and isinstance(m.get("content"), str)), "")
        if str(customer.get("mobile", "")).startswith("saved, NOT") or phone_turns.read_number(current).digits:
            return ""  # the mobile number is being given or read back: never interfere with that
        # When each detail was last asked for (-1: never; the greeting asks for the name first).
        name_at = area_at = number_at = -1
        last_user = max((i for i, m in enumerate(session.messages)
                         if m.get("role") == "user" and isinstance(m.get("content"), str)), default=0)
        for i, message in enumerate(session.messages[:last_user]):
            for question in self._questions(message):
                name_at = i if _ASKS_NAME.search(question) else name_at
                area_at = i if _ASKS_AREA.search(question) else area_at
                number_at = i if phone_turns._ASKED.search(question) else number_at
        stages = session.metadata.setdefault("not_saved_stage", {})
        skipped, force = [], False
        turns_since = lambda asked: sum(  # noqa: E731 - customer turns since `asked`, this one excluded
            1 for m in session.messages[max(asked, 0):last_user]
            if m.get("role") == "user" and isinstance(m.get("content"), str)
        )
        for detail, moved_on, asked_at in (
            ("name", max(area_at, number_at) > name_at, name_at),
            ("location", number_at > area_at >= 0, area_at),
        ):
            stage = stages.get(detail)
            # "nothing given" holds only until the agent asks for it again.
            if detail not in needed or stage == "forced" or stage == f"nothing given {asked_at}":
                continue
            if stage is not None and stage.startswith("nothing given"):
                stage = None
            if stage is None and not moved_on:
                continue
            answer = self._answer_to(session, _ASKS_NAME if detail == "name" else _ASKS_AREA)
            if not answer or self._gives_nothing(answer):
                stages[detail] = f"nothing given {asked_at}"  # a refusal, a greeting or "yes", or just a car name
                continue
            # Noticed late (other turns since): Claude will not save it by itself any more.
            late = stage == "noted" or turns_since(asked_at) >= 2
            stages[detail] = "forced" if late else "noted"
            force = force or late
            skipped.append(detail)
        if not skipped:
            return ""
        if force:
            # The note was not enough: this turn's reply must save first.
            session.metadata["save_first"] = True
        answers = {d: self._answer_to(session, _ASKS_NAME if d == "name" else _ASKS_AREA) for d in skipped}
        said = []
        for detail in skipped:
            answer = answers[detail]
            label = "name" if detail == "name" else "area or city"
            said.append(f'their {label} is not saved. They answered: "{answer}"' if answer else f"their {label} is not saved")
        return (
            f"{_NOT_SAVED_LINE}You already thanked the customer, but " + "; ".join(said) + ". Call "
            "save_customer_details with it in this reply, together with anything new in this message. Do not ask "
            "for it again and do not mention saving. If they did not actually give it (they declined, or said "
            "something else), never guess one: call save_customer_details with only what is new, or with no fields."
        )

    @staticmethod
    def _questions(message: dict[str, Any]) -> list[str]:
        """The questions in one of the agent's replies ("మీ పేరు నమోదు చేశాను." is no question about the name)."""
        if message.get("role") != "assistant" or not isinstance(message.get("content"), list):
            return []
        text = " ".join(b.get("text", "") for b in message["content"] if b.get("type") == "text")
        return [q for q in re.split(r"(?<=[.!?।])\s+", text) if q.rstrip().endswith("?")]

    def _gives_nothing(self, answer: str) -> bool:
        """A refusal, a greeting or "yes", or only a car name: no name or area to save."""
        if _REFUSAL.search(answer):
            return True
        words = re.findall(r"[^\W\d_]+", answer.lower())
        models = set()
        names = getattr(self._tool_runner, "catalog_model_names", None)
        if callable(names):
            try:
                models = {w for n in names() for w in n.lower().split()}
            except Exception:  # noqa: BLE001
                models = set()
        return all(w in _FILLER_WORDS or w in models for w in words)

    @staticmethod
    def _answer_to(session: ConversationSession, question: re.Pattern[str]) -> str:
        """What the customer said right after the agent last asked `question` (before this turn)."""
        messages = session.messages
        last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user" and isinstance(m.get("content"), str)),
                        default=0)
        asked_at = None
        for i, m in enumerate(messages[:last_user]):
            if any(question.search(q) for q in AgentOrchestrator._questions(m)):
                asked_at = i
        start = asked_at + 1 if asked_at is not None else 0
        return next(
            (str(m["content"]) for m in messages[start:last_user] if m.get("role") == "user" and isinstance(m.get("content"), str)),
            "",
        )

    def _inject_state(self, session: ConversationSession, to_claude: bool = True) -> None:
        """Append the state note after the new user message when it changed (append-only history)."""
        if not self._state_in_messages:
            return
        note = self._state_note(session) or ""
        turn_lines = self._greeting_line(session) + self._language_line(session) + self._number_line(session)
        if to_claude:
            turn_lines += self._not_saved_line(session)
            message = next((m for m in reversed(session.messages)
                            if m.get("role") == "user" and isinstance(m.get("content"), str)), None)
            if message is not None:  # (the saved transcript keeps the customer's own words)
                message["content"] = marked_language(message["content"], session.metadata.get("reply_language"))
        states = (
            _TURN_LINES.split(str(m.get("content")))[0] for m in reversed(session.messages) if m.get("role") == "system"
        )
        # A turn the backend answers is about to change the record (the number, or its "yes"): a note written now
        # would be outdated at once ("NOT yet confirmed", right after the "yes"), and Claude would later doubt a
        # confirmed number. Claude's next turn brings the current one.
        if not to_claude or next((state for state in states if state), None) == note:
            note = ""
        content = (note + turn_lines).strip()
        if content:
            self._sessions.append_message(session, "system", content)  # type: ignore[arg-type]

    @staticmethod
    def _number_as_digits(message: dict[str, Any], turn: phone_turns.PhoneTurn) -> None:
        """Keep a number the customer said in words ("seven nine eight ...") as digits in Claude's history,
        written like the read-back. Claude miscounts number words, and then doubts a correct number later on.
        (The saved transcript keeps the customer's own words.)"""
        said = phone_turns.read_number(str(message.get("content") or "")).digits
        if not said:
            return
        if turn.kind in ("valid", "changed") and phone_turns.without_prefix(said) == turn.digits:
            message["content"] = spoken_digits(turn.digits)
        else:
            message["content"] = " ".join(said)

    @staticmethod
    def _number_line(session: ConversationSession) -> str:
        """Once, right after the backend recorded the customer's "yes" to the number."""
        return _NUMBER_CONFIRMED_LINE if session.metadata.pop("number_just_confirmed", False) else ""

    def _build_turn_system_prompt(self, session: ConversationSession) -> str:
        if self._state_in_messages:
            return self._system_prompt
        language = self._language_line(session) + self._number_line(session)
        if session.turn_count == 0:
            return f"{self._system_prompt}\n{self._greeting_line(session)}{language}"
        ctx = session.metadata.get("active_context")
        if not ctx:
            return self._system_prompt + language
        ctx_json = json.dumps(ctx, ensure_ascii=False)
        return (
            f"{self._system_prompt}\n\n"
            "ACTIVE CONVERSATION CONTEXT (use this to resolve short follow-ups like "
            "'what about black?', 'what about automatic?', or 'under 15 lakhs' unless the customer switches vehicles):\n"
            f"{ctx_json}{language}"
        )

    @staticmethod
    def _update_active_context(
        session: ConversationSession,
        user_message: str,
        tool_calls: list[dict[str, Any]],
    ) -> None:
        ctx: dict[str, Any] = dict(session.metadata.get("active_context") or {})
        # Fields the customer gave as general preferences (search filters), not tied to one model.
        prefs: set[str] = set(session.metadata.get("context_preferences") or [])
        for call in tool_calls:
            inp = call.get("input") or {}
            name = call.get("name")
            new_model = inp.get("model_name")
            if new_model:
                prev_model = ctx.get("model_name")
                if prev_model and str(new_model).lower() != str(prev_model).lower():
                    # Another vehicle: the previous model's filters must not leak into this enquiry.
                    for field_name in _MODEL_SPECIFIC_FIELDS:
                        if field_name not in prefs:
                            ctx.pop(field_name, None)
                ctx.pop("compared_models", None)
            elif name == "compare_vehicles" and inp.get("model_names"):
                # Several models in focus: a follow-up no longer refers to one of them unambiguously.
                for field_name in ("model_name", *_MODEL_SPECIFIC_FIELDS):
                    if field_name not in prefs:
                        ctx.pop(field_name, None)
                ctx["compared_models"] = list(inp["model_names"])
            elif name == "search_vehicles":
                # Browsing by criteria: no single model is in focus, and the criteria are preferences.
                for field_name in ("model_name", "compared_models", *_MODEL_SPECIFIC_FIELDS):
                    if field_name not in prefs:
                        ctx.pop(field_name, None)
            for field_name in _CONTEXT_FIELDS:
                val = inp.get(field_name)
                if val is not None and val != "":
                    ctx[field_name] = val
                    if name == "search_vehicles" and field_name in _MODEL_SPECIFIC_FIELDS:
                        prefs.add(field_name)
                    elif new_model:
                        prefs.discard(field_name)  # now a filter for this specific model
            if name in _FOLLOWUP_LOOKUPS:
                session.metadata["last_lookup"] = name

        color_match = _COLOR_PATTERN.search(user_message)
        if color_match:
            ctx["color"] = _COLOR_BY_LOWER[re.sub(r"\s+", " ", color_match.group(1)).lower()]

        if ctx:
            session.metadata["active_context"] = ctx
        else:
            session.metadata.pop("active_context", None)  # everything in focus was cleared
        if prefs:
            session.metadata["context_preferences"] = sorted(prefs)

    def _commit_interrupted_turn(
        self,
        session: ConversationSession,
        snapshot_len: int,
        user_message: str,
        spoken_sentences: list[str],
        tool_calls: list[dict[str, Any]],
    ) -> Any:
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
        transcript_ref = self._record_turn(
            session.session_id, user_message, " ".join(spoken_sentences), interrupted=True
        )
        logger.info(
            "[AGENT_INTERRUPTED_COMMIT] session=%s turn=%d spoken_sentences=%d text=\"%s\"",
            session.session_id,
            session.turn_count,
            len(spoken_sentences),
            mask_sensitive_text(spoken_text),
        )
        return transcript_ref

    async def apply_heard(self, tracker: TurnInterruptionTracker) -> bool:
        """Correct an already committed turn to what the customer heard before interrupting it.

        Nothing heard: the exchange is removed, as if the turn had been cancelled before it spoke.
        Returns False when there is nothing to correct (not committed, or a newer turn builds on it).
        """
        turn = tracker.committed
        if turn is None:
            return False
        session = turn.session
        _, session_lock = await self._sessions.get_or_create_session(session.session_id)
        async with session_lock:
            start = next((i for i, m in enumerate(session.messages) if m is turn.first_message), None)
            if start is None or any(
                m.get("role") == "user" and isinstance(m.get("content"), str) for m in session.messages[start + 1 :]
            ):
                return False
            tracker.committed = None
            heard = " ".join(tracker.spoken_sentences()).strip()
            if self._number_fully_read_back(session, heard, tracker.emitted_sentences):
                # Only the question after the number was cut, and the customer answered it: nothing to correct.
                logger.info("[AGENT_HEARD] session=%s number_read_back_complete", session.session_id)
                return True
            if heard:
                # Everything before the spoken text stays byte-identical, so the prompt cache still matches.
                kept: list[dict[str, Any]] = []
                for message in session.messages[start:]:
                    if message.get("role") == "assistant" and isinstance(message.get("content"), list):
                        blocks = [b for b in message["content"] if b.get("type") != "text"]
                        if not any(b.get("type") == "tool_use" for b in blocks):
                            continue
                        message = {**message, "content": blocks}
                    kept.append(message)
                kept.append(
                    {"role": "assistant", "content": [{"type": "text", "text": f"{heard} [interrupted by customer]"}]}
                )
                session.messages[start:] = kept
            else:
                del session.messages[start:]
                session.turn_count = turn.turn_count_before
                session.metadata = turn.metadata_before
            if self._transcript_amend is not None and turn.transcript_ref is not None:
                try:
                    self._transcript_amend(turn.transcript_ref, heard or None)
                except Exception:  # noqa: BLE001 - a storage failure must never break a live call
                    logger.exception("[TRANSCRIPT_AMEND_ERROR] session=%s", session.session_id)
        logger.info("[AGENT_HEARD] session=%s sentences_written=%d heard_chars=%d",
                    session.session_id, len(tracker.emitted_sentences), len(heard))
        return True

    def _number_fully_read_back(self, session: ConversationSession, heard: str, written: list[str]) -> bool:
        """The number on record was heard in full, and the part not heard holds no digits."""
        record = self._phone_on_record(session)
        if not heard or record is None or not record[0] or not phone_turns.was_read_back(record[0], heard):
            return False
        return re.sub(r"[^0-9]", "", " ".join(written)) == re.sub(r"[^0-9]", "", heard)

    async def process_message(
        self,
        message: str,
        session_id: str | None = None,
    ) -> AgentTurnResult:
        """Process one customer message in a session, executing any requested tools."""
        # Claude must not convert digits itself: it then tends to "complete" a number that is too short.
        clean_message = to_english_digits(message.strip())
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

            snapshot_len = self._sessions.begin_turn(session)
            self._sessions.append_message(session, "user", clean_message)
            self._inject_state(session)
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
            finally:
                self._sessions.end_turn(session)

            elapsed_ms = (time.perf_counter() - turn_started) * 1000
            self._record_turn(session.session_id, clean_message, reply_text)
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
        # Claude must not convert digits itself: it then tends to "complete" a number that is too short.
        clean_message = to_english_digits(message.strip())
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

            snapshot_len = self._sessions.begin_turn(session)
            turn_count_before, metadata_before = session.turn_count, copy.deepcopy(session.metadata)

            def committed(transcript_ref: Any) -> None:
                if interruption_tracker is not None:
                    interruption_tracker.committed = CommittedTurn(
                        session, session.messages[snapshot_len], turn_count_before, metadata_before, transcript_ref
                    )

            self._sessions.append_message(session, "user", clean_message)
            phone_turn = await self._plan_phone_turn(session, clean_message)  # may confirm the number on record
            # (judges the reply language from the words as said)
            self._inject_state(session, to_claude=phone_turn is None)
            if phone_turn is not None and phone_turn.kind != "confirmed":
                self._number_as_digits(session.messages[snapshot_len], phone_turn)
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
                loop = (
                    self._run_streaming_loop(session, turn_started, state, interruption_tracker)
                    if phone_turn is None
                    else self._run_phone_turn(session, phone_turn, turn_started, state, interruption_tracker)
                )
                async for event in loop:
                    yield event
                if phone_turn is None and not (
                    phone_turns.number_read_back(" ".join(state["spoken"]))
                    and all(c["name"] in self.silent_tools for c in state["tool_calls"])
                ):
                    # (A reply that only read a number back answered a number correction, not an enquiry.)
                    self._note_enquiry(session, clean_message, state["tool_calls"], " ".join(state["spoken"]))

                session.turn_count += 1
                self._update_active_context(session, clean_message, state["tool_calls"])
                completed = True
                reply_text = " ".join(state["spoken"])
                committed(self._record_turn(session.session_id, clean_message, reply_text))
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
                        "single_pass": bool(state.get("single_pass")),
                        "prefetched": state.get("prefetched", []),
                        "unsupported_claims_dropped": state.get("unsupported_claims", 0),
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
                            committed(self._commit_interrupted_turn(
                                session=session,
                                snapshot_len=snapshot_len,
                                user_message=clean_message,
                                spoken_sentences=heard,
                                tool_calls=state["tool_calls"],
                            ))
                        else:
                            logger.warning("[AGENT_CANCELLED] session=%s status=rolled_back", session.session_id)
                            self._sessions.rollback_to(session, snapshot_len)
                        raise
                    self._sessions.rollback_to(session, snapshot_len)
                raise
            finally:
                # Trimming waits until here, so snapshot_len stayed valid for the whole turn.
                self._sessions.end_turn(session)

    # ------------------------------------------------ mobile number turns (no Claude call)

    @staticmethod
    def _last_agent_text(session: ConversationSession, before_current: bool = False) -> str:
        """What the agent said last; with `before_current`, skipping the turn in progress."""
        messages = session.messages
        if before_current:
            last_said = max(
                (i for i, m in enumerate(messages) if m.get("role") == "user" and isinstance(m.get("content"), str)),
                default=0,
            )
            messages = messages[:last_said]
        for message in reversed(messages):
            if message.get("role") == "assistant" and isinstance(message.get("content"), list):
                text = " ".join(b.get("text", "") for b in message["content"] if b.get("type") == "text").strip()
                if text:
                    return text
        return ""

    @staticmethod
    def _sentences(text: str) -> list[str]:
        chunker = SentenceChunker()
        sentences = chunker.feed(text)
        rest = chunker.flush()
        return sentences + ([rest] if rest else [])

    def _phone_on_record(self, session: ConversationSession) -> tuple[str | None, bool] | None:
        """(number, confirmed), or None when caller details are not collected."""
        read = getattr(self._tool_runner, "phone_on_record", None)
        if not callable(read) or not getattr(self._tool_runner, "collects_customer_details", False):
            return None
        try:
            return read(session.session_id)
        except Exception:  # noqa: BLE001 - Claude then handles the turn
            logger.exception("[PHONE_TURN] session=%s record unavailable", session.session_id)
            return None

    def phone_number_unfinished(self, session: ConversationSession, text: str) -> bool:
        """True while the customer is still saying their number, so the turn should wait for the rest."""
        record = self._phone_on_record(session)
        return record is not None and not record[1] and phone_turns.is_unfinished(text, self._last_agent_text(session))

    async def _plan_phone_turn(self, session: ConversationSession, message: str) -> phone_turns.PhoneTurn | None:
        """A turn the backend can answer by itself, or None for Claude."""
        partial = session.metadata.pop("phone_partial", "")
        record = self._phone_on_record(session)
        if record is None:
            return None
        try:
            turn = phone_turns.decide(
                message, stored=record[0], confirmed=record[1], partial=partial,
                last_agent_text=self._last_agent_text(session, before_current=True),
            )
        except Exception:  # noqa: BLE001 - an unexpected message must still be answered: by Claude
            logger.exception("[PHONE_TURN] session=%s not decided", session.session_id)
            return None
        if turn is not None and turn.kind == "confirmed":
            details = self._tool_runner.customer_snapshot(session.session_id) or {}  # type: ignore[union-attr]
            if details.get("still_needed") or session.metadata.get("has_enquiry"):
                # The "yes" is recorded here; Claude then asks for the missing detail, or goes back to
                # what the customer wanted.
                saved = await self._execute_tool_safely(
                    "save_customer_details", {"customer_phone": turn.digits, "phone_confirmed": True}, session.session_id
                )
                if _lookup_succeeded({"content": saved}):
                    session.metadata["number_just_confirmed"] = True
                return None
        return turn

    def _phone_reply(self, session: ConversationSession, turn: phone_turns.PhoneTurn) -> str:
        name = ""
        if turn.kind == "confirmed":
            name = (self._tool_runner.customer_snapshot(session.session_id) or {}).get("name") or ""  # type: ignore[union-attr]
        if turn.kind == "too_few":
            session.metadata["phone_partial"] = turn.digits
        return phone_turns.reply(
            turn, session.metadata.get("reply_language"), spoken_number=spoken_digits(turn.digits), name=name
        )

    async def _run_phone_turn(
        self,
        session: ConversationSession,
        turn: phone_turns.PhoneTurn,
        turn_started: float,
        state: dict[str, Any],
        interruption_tracker: TurnInterruptionTracker | None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Save or confirm the number and answer with a fixed sentence. Same events as a Claude turn."""

        def since_turn() -> float:
            return round((time.perf_counter() - turn_started) * 1000, 1)

        details = {
            "valid": {"customer_phone": turn.digits},
            "changed": {"customer_phone": turn.digits},
            "confirmed": {"customer_phone": turn.digits, "phone_confirmed": True},
        }.get(turn.kind)
        if details is not None:
            yield {"type": "tool_start", "names": ["save_customer_details"], "ms": since_turn()}
            results, timings = await self._execute_tool_batch(
                tool_use_blocks=[{"id": "phone", "name": "save_customer_details", "input": details}],
                session_id=session.session_id, tools_used=state["tools_used"], tool_calls=state["tool_calls"],
            )
            state["tools"].extend(timings)
            yield {"type": "tool_done", "timings": timings, "ms": since_turn()}
            if not _lookup_succeeded(results[0]):
                raise RuntimeError("The mobile number could not be saved.")
        text = self._phone_reply(session, turn)
        logger.info("[PHONE_TURN] session=%s kind=%s digits=%d", session.session_id, turn.kind, len(turn.digits))
        self._sessions.append_message(session, "assistant", [{"type": "text", "text": text}])
        for sentence in self._sentences(text):
            index = len(state["spoken"])
            state["spoken"].append(sentence)
            if interruption_tracker is not None:
                interruption_tracker.record_emitted(sentence)
            yield {"type": "speakable", "index": index, "text": sentence, "ms": since_turn()}

    def _booking_reply(
        self, session: ConversationSession, tool_use_blocks: list[dict[str, Any]], tool_results: list[dict[str, Any]]
    ) -> str | None:
        """The reply to a test-drive request that was just recorded, or None when Claude must write it: the
        request failed or was already there, a detail is missing or unclear, or the customer said more."""
        booking_input, result = None, {}
        for block, tool_result in zip(tool_use_blocks, tool_results):
            if not _lookup_succeeded(tool_result):
                return None
            if block["name"] == "request_test_drive" and booking_input is None:
                booking_input, result = block.get("input") or {}, json.loads(tool_result["content"])
            elif block["name"] != "save_customer_details":
                return None
        if booking_input is None or booking_input.get("customer_said_more") is not False:
            return None
        if result.get("duplicate_request") or result.get("model_name_note"):
            return None
        try:
            customer = self._tool_runner.customer_snapshot(session.session_id) or {}  # type: ignore[union-attr]
            if customer.get("still_needed"):
                return None
            request = result["request"]
            model = request["model_name"]
            if result.get("changed_request") and booking_input.get("variant_name"):
                model = f"{model} {request['variant_name']}"  # the customer must hear the new variant
            return booking.recorded_reply(
                session.metadata.get("reply_language"), customer.get("name") or "", model,
                request["preferred_date"], request["preferred_time"], bool(result.get("changed_request")),
            )
        except Exception:  # noqa: BLE001 - the request is saved; Claude then tells the customer
            logger.exception("[BOOKING_REPLY] session=%s not available", session.session_id)
            return None

    def _corrected_number(self, session: ConversationSession, tool_use_blocks: list[dict[str, Any]]) -> str | None:
        """Claude understood a correction of the number on record and nothing else: its new digits."""
        record = self._phone_on_record(session)
        if record is None or not record[0] or len(tool_use_blocks) != 1:
            return None
        block = tool_use_blocks[0]
        details = block.get("input") or {}
        if block["name"] != "save_customer_details" or not set(details) <= {"customer_phone", "phone_confirmed"}:
            return None
        digits = phone_turns.without_prefix(re.sub(r"[^0-9]", "", to_english_digits(str(details.get("customer_phone") or ""))))
        if details.get("phone_confirmed") and digits == phone_turns.number_read_back(
            self._last_agent_text(session, before_current=True)
        ):
            return None  # the customer said yes to the number just read back: a confirmation, not a change
        return digits if digits and digits != record[0] else None

    def _note_enquiry(
        self, session: ConversationSession, message: str, tool_calls: list[dict[str, Any]], reply: str = ""
    ) -> None:
        """Remember that the customer already said what they want (when in doubt, yes)."""
        saves = [c for c in tool_calls if c["name"] in self.silent_tools]
        # Also a details-only turn: no lookup, and the reply asks for the next detail (the save may be missing).
        asks_detail = bool(_ASKS_NAME.search(reply) or _ASKS_AREA.search(reply) or phone_turns._ASKED.search(reply))
        only_details = len(saves) == len(tool_calls) and (bool(saves) or asks_detail)
        if (
            any((c.get("input") or {}).get("interested_model") for c in saves)
            or (not only_details and len(message.split()) > 3)
            or _ENQUIRY_PATTERN.search(message)
            or _FACT_PATTERN.search(message)
        ):
            session.metadata["has_enquiry"] = True

    async def _run_streaming_loop(
        self,
        session: ConversationSession,
        turn_started: float,
        state: dict[str, Any],
        interruption_tracker: TurnInterruptionTracker | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        tool_definitions = self._tool_runner.tool_definitions if self._tool_runner is not None else None
        # True once a lookup in this turn returned data. Only then is Claude's text streamed straight to
        # the voice; a save, or a lookup that failed or found nothing, verifies no dealership fact.
        lookup_grounded = False
        turn_system_prompt = self._build_turn_system_prompt(session)
        corpus: FactCorpus | None = None
        dropped_this_iteration: list[str] = []

        def since_turn() -> float:
            return round((time.perf_counter() - turn_started) * 1000, 1)

        def speak(sentence: str) -> dict[str, Any]:
            idx = len(state["spoken"])
            state["spoken"].append(sentence)
            if interruption_tracker is not None:
                interruption_tracker.record_emitted(sentence)
            return {"type": "speakable", "index": idx, "text": sentence, "ms": since_turn()}

        def allow(sentence: str) -> str:
            """The part of `sentence` fit to speak: "" when it states a figure that no tool result or
            customer statement supports; remarks about saving the customer's details and English asides in a
            Telugu or Hindi reply are left out, and so are Claude's notes to itself."""
            nonlocal corpus
            parts = re.split(r"(?<=[.!?।])\s+", sentence)
            language = session.metadata.get("reply_language")
            # An English line about prices or cars is for the customer, only in the wrong language: keep it.
            kept = [
                p for p in parts
                if not _is_note(p)
                and not _SAVE_TALK_PATTERN.search(p)
                and (_FACT_PATTERN.search(p) or not is_english_aside(p, language))
            ]
            if notes := [p for p in parts if _is_note(p)]:
                logger.warning("[AGENT_GATE] session=%s dropped_meta_text=%r", session.session_id,
                               mask_sensitive_text(" ".join(notes)))
            if len(kept) < len(parts):
                dropped_this_iteration.extend(part for part in parts if part not in kept)
                sentence = " ".join(kept)
                if not sentence:
                    return ""
            if corpus is None:
                corpus = FactCorpus.from_messages(session.messages)
            missing = unsupported_claims(sentence, corpus)
            if not missing:
                return sentence
            dropped_this_iteration.append(sentence)
            state["unsupported_claims"] = state.get("unsupported_claims", 0) + 1
            logger.warning(
                "[AGENT_GATE] session=%s dropped_unsupported_claim=%s sentence=%r",
                session.session_id, missing, mask_sensitive_text(sentence),
            )
            return ""

        silent_tools = self.silent_tools

        prefetch = await self._prefetch_lookups(session, state)
        if prefetch is not None:
            for name in prefetch["names"]:
                yield {"type": "tool_use_start", "name": name, "ms": since_turn()}
            yield {"type": "tool_start", "names": prefetch["names"], "ms": since_turn()}
            yield {"type": "tool_done", "timings": prefetch["timings"], "ms": since_turn()}
            lookup_grounded = prefetch["grounded"]

        for iteration in range(self._settings.max_tool_iterations):
            logger.info(
                "[AGENT_LOOP] session=%s iteration=%d/%d mode=stream history_messages=%d",
                session.session_id,
                iteration + 1,
                self._settings.max_tool_iterations,
                len(session.messages),
            )
            speak_live = lookup_grounded
            corpus = None  # history changed since the last iteration (new tool results)
            dropped_this_iteration.clear()
            chunker = SentenceChunker()
            # Before any tool result is in (speak_live False), text is held. It is released when the
            # response turns out to need no lookup: at message end (no tool call), or as soon as a
            # record-only tool starts (the reply text is complete at that point) if it states no
            # dealership fact. Text before a lookup tool is never spoken.
            held: list[str] = []
            # A record-only reply ("Thanks, Ravi. Which area are you calling from?") waits here until the
            # save has run: it is spoken only if the save succeeded.
            pending_ack: list[str] = []
            spoken_this_iteration: list[str] = []
            lookup_requested = False
            tool_started = False
            first_token_seen = False
            final_message: Any = None
            iteration_info: dict[str, Any] = {"iteration": iteration + 1, "started_ms": since_turn()}

            # Only after a forgotten save (see _not_saved_line): this response must be that save. It costs this
            # one turn a second Claude call, which then writes the reply.
            required = (
                {"tool_choice": {"type": "tool", "name": "save_customer_details"}}
                if iteration == 0 and session.metadata.pop("save_first", False) and tool_definitions
                else {}
            )
            async for ev in self._claude.stream_message(
                system_prompt=turn_system_prompt,
                messages=session.messages,
                tools=tool_definitions,
                **required,
            ):
                if ev.kind in ("text", "tool_use_start") and not first_token_seen:
                    first_token_seen = True
                    iteration_info["first_token_ms"] = since_turn()
                    yield {"type": "claude_first_token", "iteration": iteration + 1, "ms": since_turn()}

                if ev.kind == "text":
                    if speak_live and not tool_started:
                        for sentence in chunker.feed(ev.text):
                            if sentence := allow(sentence):
                                yield speak(sentence)
                    else:
                        held.extend(chunker.feed(ev.text))
                elif ev.kind == "tool_use_start":
                    # The text part of the response is over: settle it now instead of waiting for
                    # the tool input to finish streaming.
                    is_lookup = ev.tool_name not in silent_tools
                    rest = chunker.flush()
                    if rest:
                        if speak_live and not tool_started:
                            if rest := allow(rest):  # grounded in earlier tool results this turn
                                yield speak(rest)
                        else:
                            held.append(rest)
                    if (
                        not speak_live
                        and not is_lookup
                        and not lookup_requested
                        and held
                        and not any(_FACT_PATTERN.search(s) or _META_PATTERN.search(s) for s in held)
                    ):
                        pending_ack, held = held, []
                    tool_started = True
                    lookup_requested = lookup_requested or is_lookup
                    # Early notice (before the tool input finishes streaming) so the caller can tell
                    # record-keeping tools from lookups that deserve a "let me check" filler.
                    yield {"type": "tool_use_start", "name": ev.tool_name, "ms": since_turn()}
                elif ev.kind == "message_complete":
                    final_message = ev.message
                    usage = getattr(final_message, "usage", None)
                    iteration_info.update(
                        {
                            "ttft_ms": ev.ttft_ms,
                            "call_ms": ev.total_ms,
                            "stop_reason": getattr(final_message, "stop_reason", None),
                            "input_tokens": getattr(usage, "input_tokens", None),
                            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", None) or 0,
                            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", None) or 0,
                            "output_tokens": getattr(usage, "output_tokens", None),
                        }
                    )

            if final_message is None:
                raise LLMError("Claude stream ended without a final message.")
            state["claude_iterations"].append(iteration_info)

            serialized_blocks = self._claude.serialize_content_blocks(final_message.content)
            self._sessions.append_message(session, "assistant", serialized_blocks)
            assistant_message = session.messages[-1]
            tool_use_blocks = [b for b in serialized_blocks if b.get("type") == "tool_use"]

            if final_message.stop_reason != "tool_use" or not tool_use_blocks:
                logger.info(
                    "[AGENT_DECISION] session=%s action=final_text_reply mode=stream stop_reason=%s",
                    session.session_id,
                    final_message.stop_reason,
                )
                if speak_live:
                    rest = chunker.flush()
                    if rest and (rest := allow(rest)):
                        yield speak(rest)
                else:
                    # No tool call this turn: the reply is now confirmed not to need a new lookup. Any
                    # figure in it must still come from earlier tool results in this conversation.
                    rest = chunker.flush()
                    for sentence in held + ([rest] if rest else []):
                        if sentence := allow(sentence):
                            yield speak(sentence)
                if not state["spoken"]:
                    language = session.metadata.get("reply_language")
                    # Left-out remarks that still make sense to the customer ("I have noted your name.") are better
                    # than silence; notes and plans are not.
                    harmless = [p for p in dropped_this_iteration
                                if not _is_note(p) and not (language in ("te", "hi") and _PLAN.search(p))]
                    fallback = _no_record_reply(session) if state.get("unsupported_claims") else (
                        " ".join(harmless)
                        or _REPEAT_REPLIES.get(str(language))
                        or "I apologize, I could not generate a response just now. Could you please repeat that?"
                    )
                    yield speak(fallback)
                    self._replace_unspoken_text(session.messages[-1], dropped_this_iteration, fallback)
                else:
                    self._replace_unspoken_text(session.messages[-1], dropped_this_iteration)
                    if not session.messages[-1]["content"]:
                        session.messages.pop()  # Nothing to add after a save; the API rejects an empty message.
                return

            # Tool call path: never speak unverified pre-tool text.
            if speak_live:
                rest = chunker.flush()  # grounded in earlier tool results this turn
                if rest and (rest := allow(rest)):
                    yield speak(rest)
                self._replace_unspoken_text(session.messages[-1], dropped_this_iteration)
            else:
                rest = chunker.flush()
                if rest:
                    held.append(rest)
            discarded = " ".join(held).strip()
            if discarded and any(_META_PATTERN.search(x) for x in held):
                # Keep history equal to what the caller heard, so the note is not imitated later.
                # (Only text blocks are dropped, and only when there are no thinking blocks to keep valid.)
                last = session.messages[-1]
                if not any(b.get("type") in ("thinking", "redacted_thinking") for b in last["content"]):
                    last["content"] = [b for b in last["content"] if b.get("type") != "text"]
                logger.warning("[AGENT_GATE] session=%s dropped_meta_text=%r", session.session_id,
                               mask_sensitive_text(discarded))
            if discarded:
                state["discarded_preamble_chars"] += len(discarded)
                logger.info(
                    "[AGENT_GATE] session=%s iteration=%d discarded_unverified_text_chars=%d",
                    session.session_id,
                    iteration + 1,
                    len(discarded),
                )
            # Record-only response ("Thanks Ravi, which area are you calling from?" + save tool): the
            # reply has already been spoken, so if every save succeeds the turn ends here, without a
            # second Claude call. Any failure falls through to the normal loop so Claude can react.
            corrected = self._corrected_number(session, tool_use_blocks) if iteration == 0 and not speak_live else None
            if corrected is not None:
                # Claude understood the change; the number itself is checked and read back by the backend.
                tool_use_blocks[0]["input"].pop("phone_confirmed", None)
                assistant_message["content"] = [b for b in assistant_message["content"] if b.get("type") == "tool_use"]
                yield {"type": "tool_start", "names": ["save_customer_details"], "ms": since_turn()}
                tool_results, timings = await self._execute_tool_batch(
                    tool_use_blocks=tool_use_blocks, session_id=session.session_id,
                    tools_used=state["tools_used"], tool_calls=state["tool_calls"],
                )
                state["tools"].extend(timings)
                yield {"type": "tool_done", "timings": timings, "ms": since_turn()}
                self._sessions.append_message(session, "user", tool_results)
                problem = phone_turns.problem_with(corrected)
                if _lookup_succeeded(tool_results[0]) or problem is not None:
                    text = self._phone_reply(session, phone_turns.PhoneTurn(problem or "changed", corrected))
                    self._sessions.append_message(session, "assistant", [{"type": "text", "text": text}])
                    for sentence in self._sentences(text):
                        yield speak(sentence)
                    logger.info("[PHONE_TURN] session=%s kind=corrected problem=%s", session.session_id, problem)
                    return
                continue

            single_pass = (
                not speak_live
                and pending_ack
                and not held
                and all(b["name"] in silent_tools for b in tool_use_blocks)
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
            booked = None if state["spoken"] else self._booking_reply(session, tool_use_blocks, tool_results)
            if booked is not None:
                # The request is on record and nothing else was asked: say so without a second Claude call.
                assistant_message["content"] = [b for b in assistant_message["content"] if b.get("type") != "text"]
                self._sessions.append_message(session, "user", tool_results)
                self._sessions.append_message(session, "assistant", [{"type": "text", "text": booked}])
                for sentence in self._sentences(booked):
                    yield speak(sentence)
                logger.info("[BOOKING_REPLY] session=%s language=%s", session.session_id,
                            session.metadata.get("reply_language") or "en")
                return
            if pending_ack:
                saves_ok = all(
                    _lookup_succeeded(result)
                    for block, result in zip(tool_use_blocks, tool_results)
                    if block["name"] in silent_tools
                )
                if saves_ok:
                    if session.metadata.get("reply_language") in ("te", "hi") and any(
                        b["name"] not in silent_tools for b in tool_use_blocks
                    ):
                        # The full reply comes after these tools, so an English lead-in is not needed.
                        parts = [p for s in pending_ack for p in re.split(r"(?<=[.!?।])\s+", s)]
                        dropped_this_iteration.extend(p for p in parts if is_only_english(p))
                        pending_ack = [p for p in parts if not is_only_english(p)]
                    for sentence in pending_ack:
                        if sentence := allow(sentence):
                            spoken_this_iteration.append(sentence)
                            yield speak(sentence)
                    self._replace_unspoken_text(assistant_message, dropped_this_iteration)
                else:
                    # The save failed: the acknowledgment was never spoken, so it leaves history too.
                    logger.info("[AGENT_GATE] session=%s withheld_ack_after_failed_save=%r",
                                session.session_id, mask_sensitive_text(" ".join(pending_ack)))
                    self._replace_unspoken_text(assistant_message, pending_ack)
            settled = bool(single_pass) and self._records_settled(tool_use_blocks, tool_results, spoken_this_iteration)
            if spoken_this_iteration and not settled:
                # The reply before the tool call was already spoken: the next call must not repeat it.
                tool_results = tool_results + [{
                    "type": "text",
                    "text": "(The customer has already heard the reply you wrote before this tool call. "
                    "Continue from there without repeating any of it. If it did not ask them anything, "
                    "ask the one question in next_step now, unless they declined that detail or are ending the call.)",
                }]
            if not settled:
                tool_results = tool_results + self._language_after_tools(session)
            self._sessions.append_message(session, "user", tool_results)
            lookup_grounded = lookup_grounded or any(
                block["name"] not in silent_tools and _lookup_succeeded(result)
                for block, result in zip(tool_use_blocks, tool_results)
            )
            if settled:
                logger.info(
                    "[AGENT_DECISION] session=%s action=single_pass_record_turn tools=%s",
                    session.session_id,
                    [b["name"] for b in tool_use_blocks],
                )
                state["single_pass"] = True
                return

        logger.warning(
            "[AGENT_LOOP_LIMIT] session=%s max_iterations=%d mode=stream",
            session.session_id,
            self._settings.max_tool_iterations,
        )
        yield speak(
            "I am sorry, it is taking me longer than expected to look up those details. "
            "Could you please rephrase your question?"
        )

    async def _prefetch_lookups(self, session: ConversationSession, state: dict[str, Any]) -> dict[str, Any] | None:
        """Run the lookup a clear price/comparison question needs before Claude's first call.

        The call and its result are added to history as a normal tool_use / tool_result exchange,
        so Claude answers from verified data in its first response (one call instead of two). It is
        free to call further tools if the prefetched data does not cover the question.
        """
        planner = getattr(self._tool_runner, "plan_prefetch", None)
        if not self._settings.prefetch_lookups or not callable(planner):
            return None
        user_text = next(
            (m["content"] for m in reversed(session.messages) if m.get("role") == "user" and isinstance(m.get("content"), str)),
            "",
        )
        context: dict[str, Any] = dict(session.metadata.get("active_context") or {})
        if session.metadata.get("last_lookup"):
            context["last_lookup"] = session.metadata["last_lookup"]
        try:
            if context and "context" in inspect.signature(planner).parameters:
                planned = planner(user_text, context=context)
            else:
                planned = planner(user_text)
        except Exception:  # noqa: BLE001 - prefetch is an optimisation only
            logger.exception("[AGENT_PREFETCH_ERROR] session=%s", session.session_id)
            return None
        if not planned:
            return None
        blocks = [
            {"type": "tool_use", "id": f"prefetch_{uuid.uuid4().hex[:20]}", "name": name, "input": tool_input}
            for name, tool_input in planned
        ]
        tools_used: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results, timings = await self._execute_tool_batch(
            tool_use_blocks=blocks, session_id=session.session_id, tools_used=tools_used, tool_calls=tool_calls,
        )
        # A result Claude already has earlier in this conversation adds only tokens: drop it and let
        # Claude answer from the history.
        seen = {
            b.get("content")
            for m in session.messages
            if m.get("role") == "user" and isinstance(m.get("content"), list)
            for b in m["content"]
            if isinstance(b, dict) and b.get("type") == "tool_result"
        }
        keep = [i for i, r in enumerate(tool_results) if r.get("content") not in seen]
        if len(keep) < len(blocks):
            logger.info("[AGENT_PREFETCH] session=%s skipped_already_in_history=%s", session.session_id,
                        [b["name"] for i, b in enumerate(blocks) if i not in keep])
        if not keep:
            return None
        blocks = [blocks[i] for i in keep]
        tool_results = [tool_results[i] for i in keep]
        state["tools_used"].extend(tools_used[i] for i in keep)
        state["tool_calls"].extend(tool_calls[i] for i in keep)
        self._sessions.append_message(session, "assistant", blocks)
        self._sessions.append_message(session, "user", tool_results + self._language_after_tools(session))
        state["tools"].extend(timings)
        state["prefetched"] = [b["name"] for b in blocks]
        logger.info(
            "[AGENT_PREFETCH] session=%s tools=%s",
            session.session_id,
            json.dumps([{"name": b["name"], "input": sanitize_for_log(b["input"])} for b in blocks], ensure_ascii=False),
        )
        return {
            "names": [b["name"] for b in blocks],
            "timings": timings,
            "grounded": any(_lookup_succeeded(r) for r in tool_results),
        }

    @staticmethod
    def _replace_unspoken_text(message: dict[str, Any], dropped: list[str], fallback: str | None = None) -> None:
        """Remove sentences that were not spoken from Claude's stored reply, so history matches what the
        customer heard and Claude does not build on an unsupported figure in later turns."""
        if not dropped and fallback is None:
            return
        content = message.get("content")
        if message.get("role") != "assistant" or not isinstance(content, list):
            return
        if any(b.get("type") in ("thinking", "redacted_thinking") for b in content):
            return  # thinking blocks must stay byte-identical; leave the reply as is
        kept: list[dict[str, Any]] = []
        for block in content:
            if block.get("type") == "text":
                text = block.get("text", "")
                for sentence in dropped:
                    text = text.replace(sentence, "")
                text = re.sub(r"\s{2,}", " ", text).strip()
                if text:
                    kept.append({**block, "text": text})
            else:
                kept.append(block)
        if fallback is not None and not any(b.get("type") == "text" for b in kept):
            kept.insert(0, {"type": "text", "text": fallback})
        if not kept:
            kept = [{"type": "text", "text": fallback or _NO_RECORD_REPLY}]
        message["content"] = kept

    @staticmethod
    def _records_settled(
        tool_use_blocks: list[dict[str, Any]],
        tool_results: list[dict[str, Any]],
        spoken: list[str],
    ) -> bool:
        """True when every record-keeping call succeeded and the spoken reply already covers it.

        While details are being collected (up to the confirmed number), the reply must have asked the
        customer something. A bare "Thank you, Ravi." leaves them in silence, so it gets a second call.

        A newly given mobile number must be read back: the turn only ends if the spoken text already
        contains exactly the digits that were saved (so a misheard or normalised number gets a second
        call that reads back what is actually on record).
        """
        asked = any("?" in sentence for sentence in spoken)
        spoken_digits = re.sub(r"\D", "", " ".join(spoken))
        for block, result in zip(tool_use_blocks, tool_results):
            try:
                payload = json.loads(result.get("content") or "{}")
            except (TypeError, ValueError):
                return False
            if not isinstance(payload, dict) or payload.get("success") is not True:
                return False
            collecting = payload.get("still_needed") or (block.get("input") or {}).get("phone_confirmed")
            if collecting and not asked:
                return False
            saved = payload.get("saved") or {}
            if (block.get("input") or {}).get("customer_phone") and not saved.get("phone_confirmed"):
                saved_phone = str((payload.get("saved") or {}).get("customer_phone") or "")
                saved_digits = re.sub(r"\D", "", saved_phone)[-10:]
                if not saved_digits or saved_digits not in spoken_digits:
                    return False
        return True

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
