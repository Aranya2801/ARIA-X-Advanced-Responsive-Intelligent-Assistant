from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from aria.api.deps import current_user, services
from aria.db import User
from aria.orchestrator import Services
from aria.voice import VoiceUnavailable

router = APIRouter(tags=["system"])


class SpeakIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


@router.get("/api/health")
async def health(sv: Services = Depends(services)):
    return {
        "status": "ok",
        "version": sv.settings.version,
        "llm": [p.name for p in sv.llm.active()],
        "embeddings": sv.memory.embedder.name,
    }


@router.get("/metrics", include_in_schema=False)
async def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/api/router/explain")
async def explain_route(text: str, _: User = Depends(current_user), sv: Services = Depends(services)):
    """Shows what the intent router would do with a sentence. Useful when tuning."""
    d = sv.router.route_local(text)
    probs = dict(sorted(d.probs.items(), key=lambda kv: -kv[1])) if d.probs else {}
    return {"intent": d.intent, "stage": d.stage, "confidence": d.confidence,
            "threshold": sv.router.threshold, "probs": probs, "latency_ms": d.latency_ms}


@router.get("/api/voice/capabilities")
async def voice_caps(request: Request):
    return request.app.state.voice.capabilities


@router.post("/api/voice/transcribe")
async def transcribe(request: Request, audio: UploadFile = File(...), _: User = Depends(current_user)):
    data = await audio.read()
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(413, "Audio too long")
    try:
        text = await request.app.state.voice.transcribe(
            data, audio.filename or "speech.webm", audio.content_type or "audio/webm")
    except VoiceUnavailable as e:
        raise HTTPException(503, str(e)) from e
    return {"text": text}


@router.post("/api/voice/speak")
async def speak(body: SpeakIn, request: Request, _: User = Depends(current_user)):
    try:
        audio, mime = await request.app.state.voice.speak(body.text)
    except VoiceUnavailable:
        # 204 tells the UI to use the browser's own speechSynthesis
        return Response(status_code=204)
    return Response(content=audio, media_type=mime)
