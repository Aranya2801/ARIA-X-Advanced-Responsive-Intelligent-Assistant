"""Chat model providers.

I call the HTTP APIs with httpx instead of pulling in three different SDKs.
Every provider exposes the same two calls, complete() and stream(), so the
fallback chain doesn't need to know which one it is talking to.
"""
from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from aria.config import Settings

log = logging.getLogger(__name__)


@dataclass
class ChatRequest:
    system: str
    messages: list[dict]  # [{"role": "user"|"assistant", "content": str}]
    temperature: float = 0.6
    max_tokens: int = 700
    images: list[str] = field(default_factory=list)  # data URLs, attached to last user turn


class ProviderError(RuntimeError):
    pass


class Provider(Protocol):
    name: str
    supports_vision: bool

    def available(self) -> bool: ...
    async def complete(self, req: ChatRequest) -> str: ...
    def stream(self, req: ChatRequest) -> AsyncIterator[str]: ...


class OpenAIProvider:
    name = "openai"
    supports_vision = True

    def __init__(self, s: Settings, client: httpx.AsyncClient):
        self.s, self.client = s, client

    def available(self) -> bool:
        return bool(self.s.openai_api_key)

    def _payload(self, req: ChatRequest, stream: bool) -> dict:
        msgs = [{"role": "system", "content": req.system}, *req.messages]
        model = self.s.openai_model
        if req.images:
            model = self.s.openai_vision_model
            last = msgs[-1]
            msgs[-1] = {
                "role": "user",
                "content": [{"type": "text", "text": last["content"]}]
                + [{"type": "image_url", "image_url": {"url": u}} for u in req.images],
            }
        return {
            "model": model,
            "messages": msgs,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            "stream": stream,
        }

    @property
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.s.openai_api_key}"}

    async def complete(self, req: ChatRequest) -> str:
        r = await self.client.post(
            f"{self.s.openai_base_url}/chat/completions",
            json=self._payload(req, False), headers=self._headers,
        )
        _raise_for(r, self.name)
        return r.json()["choices"][0]["message"]["content"] or ""

    async def stream(self, req: ChatRequest) -> AsyncIterator[str]:
        async with self.client.stream(
            "POST", f"{self.s.openai_base_url}/chat/completions",
            json=self._payload(req, True), headers=self._headers,
        ) as r:
            if r.status_code >= 400:
                await r.aread()
                _raise_for(r, self.name)
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                choices = json.loads(data).get("choices") or []
                if choices and (piece := choices[0].get("delta", {}).get("content")):
                    yield piece


class AnthropicProvider:
    name = "anthropic"
    supports_vision = True
    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, s: Settings, client: httpx.AsyncClient):
        self.s, self.client = s, client

    def available(self) -> bool:
        return bool(self.s.anthropic_api_key)

    def _payload(self, req: ChatRequest, stream: bool) -> dict:
        msgs = list(req.messages)
        if req.images:
            blocks = []
            for url in req.images:
                media, b64 = url.removeprefix("data:").split(";base64,", 1)
                blocks.append({"type": "image",
                               "source": {"type": "base64", "media_type": media, "data": b64}})
            msgs[-1] = {"role": "user", "content": blocks + [{"type": "text", "text": msgs[-1]["content"]}]}
        return {
            "model": self.s.anthropic_model,
            "system": req.system,
            "messages": msgs,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "stream": stream,
        }

    @property
    def _headers(self) -> dict:
        return {"x-api-key": self.s.anthropic_api_key, "anthropic-version": "2023-06-01"}

    async def complete(self, req: ChatRequest) -> str:
        r = await self.client.post(self.url, json=self._payload(req, False), headers=self._headers)
        _raise_for(r, self.name)
        return "".join(b.get("text", "") for b in r.json()["content"])

    async def stream(self, req: ChatRequest) -> AsyncIterator[str]:
        async with self.client.stream("POST", self.url, json=self._payload(req, True),
                                      headers=self._headers) as r:
            if r.status_code >= 400:
                await r.aread()
                _raise_for(r, self.name)
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                ev = json.loads(line[6:])
                if ev.get("type") == "content_block_delta":
                    if text := ev["delta"].get("text"):
                        yield text


class OllamaProvider:
    """Local models through Ollama. No vision here (llava works, but I haven't wired it)."""

    name = "ollama"
    supports_vision = False

    def __init__(self, s: Settings, client: httpx.AsyncClient):
        self.s, self.client = s, client

    def available(self) -> bool:
        return bool(self.s.ollama_url)

    def _payload(self, req: ChatRequest, stream: bool) -> dict:
        return {
            "model": self.s.ollama_model,
            "messages": [{"role": "system", "content": req.system}, *req.messages],
            "stream": stream,
            "options": {"temperature": req.temperature, "num_predict": req.max_tokens},
        }

    async def complete(self, req: ChatRequest) -> str:
        r = await self.client.post(f"{self.s.ollama_url}/api/chat", json=self._payload(req, False))
        _raise_for(r, self.name)
        return r.json()["message"]["content"]

    async def stream(self, req: ChatRequest) -> AsyncIterator[str]:
        async with self.client.stream("POST", f"{self.s.ollama_url}/api/chat",
                                      json=self._payload(req, True)) as r:
            if r.status_code >= 400:
                await r.aread()
                _raise_for(r, self.name)
            async for line in r.aiter_lines():
                if line.strip():
                    chunk = json.loads(line)
                    if text := chunk.get("message", {}).get("content"):
                        yield text


def _raise_for(r: httpx.Response, name: str) -> None:
    if r.status_code >= 400:
        raise ProviderError(f"{name} returned {r.status_code}: {r.text[:200]}")
