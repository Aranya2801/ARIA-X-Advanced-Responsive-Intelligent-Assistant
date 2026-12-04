"""Speech in and out.

Server side STT/TTS only kicks in when keys are configured. Without them the
frontend uses the browser's Web Speech API for both directions (works well in
Chrome and Edge, partly in Safari, not at all in Firefox for recognition).
"""
from __future__ import annotations

import logging
import re

import httpx

from aria.config import Settings

log = logging.getLogger(__name__)


class VoiceUnavailable(RuntimeError):
    pass


def speakable(text: str) -> str:
    """Strip markdown and code so TTS doesn't read out asterisks and braces."""
    text = re.sub(r"```.*?```", " (code shown on screen) ", text, flags=re.S)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_#>|]+", "", text)
    text = re.sub(r"\[\d+\]", "", text)
    return re.sub(r"\s+", " ", text).strip()[:2500]


class VoiceEngine:
    def __init__(self, s: Settings, client: httpx.AsyncClient):
        self.s, self.client = s, client

    @property
    def capabilities(self) -> dict:
        tts = "elevenlabs" if self.s.elevenlabs_api_key else ("openai" if self.s.openai_api_key else "browser")
        return {"stt": "openai" if self.s.openai_api_key else "browser", "tts": tts}

    async def transcribe(self, audio: bytes, filename: str, content_type: str) -> str:
        if not self.s.openai_api_key:
            raise VoiceUnavailable("no speech-to-text provider configured")
        r = await self.client.post(
            f"{self.s.openai_base_url}/audio/transcriptions",
            headers={"Authorization": f"Bearer {self.s.openai_api_key}"},
            data={"model": self.s.stt_model},
            files={"file": (filename, audio, content_type)},
            timeout=60,
        )
        if r.status_code >= 400:
            raise VoiceUnavailable(f"transcription failed ({r.status_code})")
        return r.json().get("text", "").strip()

    async def speak(self, text: str) -> tuple[bytes, str]:
        text = speakable(text)
        if self.s.elevenlabs_api_key:
            try:
                return await self._elevenlabs(text), "audio/mpeg"
            except httpx.HTTPError as e:
                log.warning("elevenlabs failed, trying openai: %s", e)
        if self.s.openai_api_key:
            r = await self.client.post(
                f"{self.s.openai_base_url}/audio/speech",
                headers={"Authorization": f"Bearer {self.s.openai_api_key}"},
                json={"model": "tts-1", "voice": "nova", "input": text, "response_format": "mp3"},
                timeout=60,
            )
            if r.status_code < 400:
                return r.content, "audio/mpeg"
        raise VoiceUnavailable("no text-to-speech provider configured")

    async def _elevenlabs(self, text: str) -> bytes:
        r = await self.client.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{self.s.elevenlabs_voice_id}",
            headers={"xi-api-key": self.s.elevenlabs_api_key, "accept": "audio/mpeg"},
            json={"text": text, "model_id": self.s.elevenlabs_model,
                  "voice_settings": {"stability": 0.45, "similarity_boost": 0.8}},
            timeout=60,
        )
        r.raise_for_status()
        return r.content
