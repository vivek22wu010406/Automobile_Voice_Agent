"""FastAPI WebSocket route for real-time full-duplex voice conversations."""

import json
import logging
from typing import Any

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from backend.services.realtime_session import DuplexVoiceSession

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/voice", tags=["Voice Realtime"])


@router.websocket("/ws")
async def realtime_voice_websocket(
    websocket: WebSocket,
    session_id: str | None = Query(default=None),
    language_code: str = Query(default="auto"),
    input_sample_rate: int = Query(default=16000),
    output_sample_rate: int | None = Query(default=None),
    voice_id: str | None = Query(default=None),
    listen: bool = Query(default=True),
) -> None:
    """Full-duplex voice conversation channel.

    Inbound frames:
      - Binary frames: raw 16-bit mono little-endian PCM microphone audio (16 kHz or 8 kHz).
      - JSON text frames:
          {"type": "barge_in", "turn_id": 1, "played_indices": [0], "last_fraction": 0.4}
          {"type": "barge_in_suspect", "turn_id": 1}   a sound during playback; the page has paused the reply
          {"type": "playback_done", "turn_id": 1}      no longer suspected: the page carried on or had finished
          {"type": "playback_report", "turn_id": 1, "played_indices": [], "last_fraction": null}
          {"type": "speech_end"}
          {"type": "text_input", "text": "..."}
          {"type": "ping", "client_ts": 123.4}
          {"type": "greeting_playback", "status": "completed" | "interrupted", "played_ms": 1800}

    The server sends {"type": "greeting", text + audio} at most once per session. `listen=false` opens
    the channel without speech recognition (no microphone available), just to deliver that greeting.
    """
    await websocket.accept()
    app = websocket.app
    settings = app.state.settings

    if session_id and session_id.strip():
        existing = await app.state.session_manager.get_session(session_id.strip())
        if existing is not None and existing.status == "ended":
            await websocket.send_json(
                {"type": "error", "turn_id": None, "stage": "session", "detail": f"Session '{session_id}' has already ended."}
            )
            await websocket.close(code=1008)
            return

    async def send_json(payload: dict[str, Any]) -> None:
        await websocket.send_json(payload)

    duplex = DuplexVoiceSession(
        settings=settings,
        session_manager=app.state.session_manager,
        sarvam_client=app.state.sarvam_client,
        orchestrator=app.state.orchestrator,
        cartesia_client=app.state.cartesia_client,
        send_event=send_json,
        session_id=session_id,
        language_code=language_code,
        input_sample_rate=input_sample_rate,
        output_sample_rate=output_sample_rate,
        voice_id=voice_id,
        greeting=app.state.greeting,
        fallbacks=app.state.spoken_fallbacks,
        listen=listen,
    )

    try:
        await duplex.start()
        if not listen and not await duplex.greeting_sent():
            await websocket.close()  # Already greeted, or no audio: nothing to do on this channel.
            return
        while True:
            message = await websocket.receive()
            msg_type = message.get("type")
            if msg_type == "websocket.disconnect":
                break

            raw_bytes = message.get("bytes")
            if raw_bytes is not None:
                await duplex.feed_pcm(raw_bytes)
                continue

            raw_text = message.get("text")
            if raw_text:
                try:
                    data = json.loads(raw_text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(data, dict):
                    continue
                ev_type = data.get("type")
                if ev_type in ("barge_in", "playback_report"):
                    played = data.get("played_indices")
                    played_list = [int(x) for x in played] if isinstance(played, list) else None
                    turn_ref = int(data["turn_id"]) if isinstance(data.get("turn_id"), int) else None
                    fraction = data.get("last_fraction")
                    fraction = float(fraction) if isinstance(fraction, (int, float)) else None
                    if ev_type == "playback_report":
                        if turn_ref is not None and played_list is not None:
                            await duplex.report_playback(turn_ref, played_list, fraction)
                        continue
                    await duplex.handle_barge_in(
                        interrupted_turn_id=turn_ref,
                        played_indices=played_list,
                        reason=str(data.get("reason") or "vad"),
                        preserve_unspoken_prefix=bool(data.get("preserve_unspoken_prefix", True)),
                        last_fraction=fraction,
                    )
                elif ev_type in ("barge_in_suspect", "playback_done"):
                    if isinstance(data.get("turn_id"), int):
                        act = duplex.suspect_barge_in if ev_type == "barge_in_suspect" else duplex.playback_done
                        act(data["turn_id"])
                elif ev_type in ("speech_end", "flush"):
                    await duplex.flush_stt()
                elif ev_type == "text_input":
                    await duplex.submit_text_turn(str(data.get("text") or ""))
                elif ev_type == "greeting_playback":
                    played_ms = data.get("played_ms")
                    duplex.report_greeting(
                        completed=data.get("status") == "completed",
                        played_ms=int(played_ms) if isinstance(played_ms, (int, float)) else None,
                    )
                elif ev_type == "ping":
                    await send_json({"type": "pong", "client_ts": data.get("client_ts")})
    except WebSocketDisconnect:
        logger.info("[DUPLEX_WS_DISCONNECT] session=%s", duplex.session_id)
    except Exception:
        logger.exception("[DUPLEX_WS_ERROR] session=%s", duplex.session_id)
    finally:
        await duplex.close()
