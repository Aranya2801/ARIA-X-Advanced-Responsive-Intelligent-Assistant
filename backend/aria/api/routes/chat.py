import logging
import uuid

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from sqlalchemy import select

from aria.api.deps import current_user, orchestrator, services, user_from_token
from aria.db import Message, User
from aria.orchestrator import Orchestrator, Services

log = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])

MAX_IMAGE_CHARS = 8_000_000  # ~6 MB image once base64 encoded


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    session_id: str | None = None
    images: list[str] = Field(default_factory=list, max_length=4)
    tz: str | None = Field(default=None, max_length=64)  # IANA name, e.g. Asia/Kolkata


@router.post("/api/chat")
async def chat(body: ChatIn, user: User = Depends(current_user), orch: Orchestrator = Depends(orchestrator)):
    """Non-streaming version, handy for curl and tests. The UI uses the websocket."""
    session_id = body.session_id or uuid.uuid4().hex
    text, done, route = [], {}, {}
    async for ev in orch.handle(user, body.message, session_id, _valid_images(body.images), body.tz):
        if ev["type"] == "token":
            text.append(ev["text"])
        elif ev["type"] == "route":
            route = ev
        elif ev["type"] == "done":
            done = ev
    return {"session_id": session_id, "reply": "".join(text).strip(),
            "confidence": route.get("confidence"), **{k: v for k, v in done.items() if k != "type"}}


@router.get("/api/chat/history")
async def history(session_id: str | None = None, limit: int = 50,
                  user: User = Depends(current_user), sv: Services = Depends(services)):
    q = select(Message).where(Message.user_id == user.id)
    if session_id:
        q = q.where(Message.session_id == session_id)
    q = q.order_by(Message.id.desc()).limit(min(limit, 200))
    async with sv.db.session() as s:
        rows = (await s.execute(q)).scalars().all()
    return [{"role": m.role, "content": m.content, "intent": m.intent, "session_id": m.session_id,
             "created_at": m.created_at} for m in reversed(rows)]


@router.websocket("/ws/chat")
async def chat_ws(ws: WebSocket):
    sv: Services = ws.app.state.services
    orch: Orchestrator = ws.app.state.orchestrator
    user = await user_from_token(ws.query_params.get("token"), sv)
    if user is None:
        await ws.close(code=4401)
        return
    await ws.accept()
    session_id = ws.query_params.get("session") or uuid.uuid4().hex
    tz = ws.query_params.get("tz")
    await ws.send_json({"type": "ready", "session_id": session_id})
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "ping":
                await ws.send_json({"type": "pong"})
                continue
            text = str(msg.get("text", "")).strip()[:8000]
            if not text:
                continue
            images = _valid_images(msg.get("images") or [])
            async for ev in orch.handle(user, text, session_id, images, tz):
                await ws.send_json(ev)
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("websocket error")
        await ws.close(code=1011)


def _valid_images(images: list) -> list[str]:
    ok = []
    for img in images[:4]:
        if isinstance(img, str) and img.startswith("data:image/") and ";base64," in img \
                and len(img) <= MAX_IMAGE_CHARS:
            ok.append(img)
    return ok
