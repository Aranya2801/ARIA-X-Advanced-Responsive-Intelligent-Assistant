from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from aria import metrics
from aria.config import Settings
from aria.llm.offline import OfflineProvider
from aria.llm.providers import (
    AnthropicProvider,
    ChatRequest,
    OllamaProvider,
    OpenAIProvider,
    ProviderError,
)

log = logging.getLogger(__name__)

_FACTORIES = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "ollama": OllamaProvider,
}


@dataclass
class StreamInfo:
    provider: str = ""
    first_token_ms: float | None = None


class LLMChain:
    """Tries providers in order until one answers.

    For streaming we can only fall back before the first token has gone out.
    Once text has reached the user, switching models mid-sentence would be
    worse than just reporting the error.
    """

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None):
        self.client = client or httpx.AsyncClient(timeout=settings.llm_timeout)
        self.providers = []
        for name in settings.llm_providers:
            if name == "offline":
                self.providers.append(OfflineProvider())
            elif name in _FACTORIES:
                self.providers.append(_FACTORIES[name](settings, self.client))
            else:
                log.warning("unknown provider %r in LLM_PROVIDERS, skipping", name)
        if not any(p.name == "offline" for p in self.providers):
            self.providers.append(OfflineProvider())

    def active(self, vision: bool = False) -> list:
        return [p for p in self.providers if p.available() and (p.supports_vision or not vision)]

    @property
    def has_real_model(self) -> bool:
        return any(p.name != "offline" for p in self.active())

    async def complete(self, req: ChatRequest) -> tuple[str, str]:
        last_err: Exception | None = None
        for p in self.active(vision=bool(req.images)):
            t0 = time.perf_counter()
            try:
                text = await p.complete(req)
                metrics.LLM_LATENCY.labels(p.name).observe(time.perf_counter() - t0)
                return text, p.name
            except (ProviderError, httpx.HTTPError, KeyError, ValueError) as e:
                metrics.LLM_ERRORS.labels(p.name).inc()
                log.warning("provider %s failed: %s", p.name, e)
                last_err = e
        raise ProviderError(f"no provider could answer ({last_err})")

    async def stream(self, req: ChatRequest, info: StreamInfo) -> AsyncIterator[str]:
        last_err: Exception | None = None
        for p in self.active(vision=bool(req.images)):
            t0 = time.perf_counter()
            started = False
            try:
                async for piece in p.stream(req):
                    if not started:
                        started = True
                        info.provider = p.name
                        info.first_token_ms = (time.perf_counter() - t0) * 1000
                    yield piece
                metrics.LLM_LATENCY.labels(p.name).observe(time.perf_counter() - t0)
                return
            except (ProviderError, httpx.HTTPError, KeyError, ValueError) as e:
                metrics.LLM_ERRORS.labels(p.name).inc()
                if started:
                    raise
                log.warning("provider %s failed before first token: %s", p.name, e)
                last_err = e
        raise ProviderError(f"no provider could answer ({last_err})")

    async def aclose(self) -> None:
        await self.client.aclose()
