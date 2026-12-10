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
) -> None:
    """Full-duplex voice conversation channel.

    Inbound frames:
      - Binary frames: raw 16-bit mono little-endian PCM microphone audio (16 kHz or 8 kHz).
      - JSON text frames:
          {"type": "barge_in", "turn_id": 1, "played_indices": [0]}
          {"type": "speech_end"}
          {"type": "text_input", "text": "..."}
          {"type": "ping", "client_ts": 123.4}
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
    )

    try:
        await duplex.start()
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
                if ev_type == "barge_in":
                    played = data.get("played_indices")
                    played_list = [int(x) for x in played] if isinstance(played, list) else None
                    turn_ref = int(data["turn_id"]) if isinstance(data.get("turn_id"), int) else None
                    await duplex.handle_barge_in(
                        interrupted_turn_id=turn_ref,
                        played_indices=played_list,
                        reason=str(data.get("reason") or "vad"),
                        preserve_unspoken_prefix=bool(data.get("preserve_unspoken_prefix", True)),
                    )
                elif ev_type in ("speech_end", "flush"):
                    await duplex.flush_stt()
                elif ev_type == "text_input":
                    await duplex.submit_text_turn(str(data.get("text") or ""))
                elif ev_type == "ping":
                    await send_json({"type": "pong", "client_ts": data.get("client_ts")})
    except WebSocketDisconnect:
        logger.info("[DUPLEX_WS_DISCONNECT] session=%s", duplex.session_id)
    except Exception:
        logger.exception("[DUPLEX_WS_ERROR] session=%s", duplex.session_id)
    finally:
        await duplex.close()
