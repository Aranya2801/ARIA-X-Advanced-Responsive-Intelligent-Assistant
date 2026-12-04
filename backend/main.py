import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from aria.api.routes import auth, chat, data, system
from aria.config import BACKEND_DIR, Settings, get_settings
from aria.db import Database
from aria.llm.chain import LLMChain
from aria.memory.embeddings import make_embedder
from aria.memory.scoring import Weights
from aria.memory.store import MemoryStore
from aria.nlu.router import HybridRouter
from aria.orchestrator import Orchestrator, Services
from aria.security.middleware import RateLimitMiddleware, SecurityHeadersMiddleware
from aria.voice import VoiceEngine


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    log = logging.getLogger("aria")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = Database(settings.database_url)
        await db.create_all()
        http = httpx.AsyncClient(timeout=settings.llm_timeout)
        llm = LLMChain(settings, http)
        router = HybridRouter.load_or_train(
            settings.router_model_path, BACKEND_DIR / "data" / "intents" / "train.tsv",
            threshold=settings.router_threshold, llm=llm, use_llm=settings.router_use_llm,
        )
        weights = Weights(settings.memory_w_relevance, settings.memory_w_recency,
                          settings.memory_w_importance, settings.memory_half_life_hours,
                          settings.memory_min_relevance, gate=settings.memory_gate)
        memory = MemoryStore(db, make_embedder(settings), weights, settings.memory_dedup_threshold,
                             temporal_cue=settings.memory_temporal_cue)
        sv = Services(settings, db, llm, memory, router, http)
        app.state.services = sv
        app.state.orchestrator = Orchestrator(sv)
        app.state.voice = VoiceEngine(settings, http)
        log.info("ARIA up. LLM providers: %s", [p.name for p in llm.active()])
        if not llm.has_real_model:
            log.warning("No LLM key found, running in offline mode")
        yield
        await http.aclose()
        await db.dispose()

    app = FastAPI(title=settings.app_name, version=settings.version, lifespan=lifespan,
                  docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.add_middleware(RateLimitMiddleware, per_minute=settings.rate_limit_per_minute)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(CORSMiddleware, allow_origins=settings.allowed_origins, allow_credentials=True,
                       allow_methods=["*"], allow_headers=["*"])
    for r in (auth.router, chat.router, data.router, system.router):
        app.include_router(r)
    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    s = get_settings()
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=s.debug)
