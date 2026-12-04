import secrets
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"), env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "ARIA X"
    version: str = "2.1.0"
    debug: bool = False
    log_level: str = "INFO"

    # If this is left empty we generate one per process. Fine for dev,
    # but every restart logs everyone out, so set it in .env.
    secret_key: str = ""
    allowed_origins: list[str] = ["http://localhost:3000", "http://localhost:5173"]

    database_url: str = f"sqlite+aiosqlite:///{BACKEND_DIR / 'data' / 'aria.db'}"

    # LLM providers, tried left to right. "offline" never fails, so it should
    # stay last; it lets the app run (and the tests pass) with no keys at all.
    llm_providers: list[str] = ["openai", "anthropic", "ollama", "offline"]
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_vision_model: str = "gpt-4o"
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-20250514"
    ollama_url: str = ""  # e.g. http://localhost:11434
    ollama_model: str = "llama3.1"
    llm_timeout: float = 30.0

    research_enabled: bool = True  # Wikipedia lookups; tests switch this off

    # voice
    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = "EXAVITQu4vr4xnSDxMaL"
    elevenlabs_model: str = "eleven_turbo_v2_5"
    stt_model: str = "whisper-1"

    # intent router
    router_model_path: Path = BACKEND_DIR / "data" / "router.joblib"
    router_threshold: float = 0.55  # picked by CV on train, see eval/eval_router.py
    router_use_llm: bool = True

    # memory
    embedding_backend: str = "hashing"  # hashing | wordvec | hybrid | openai
    embedding_dim: int = 1024
    memory_top_k: int = 4
    memory_w_relevance: float = 1.0
    memory_w_recency: float = 0.5
    memory_w_importance: float = 0.0  # hurt retrieval in the ablation; still used for profile facts
    memory_gate: float = 0.8
    memory_temporal_cue: bool = True
    memory_half_life_hours: float = 24 * 14
    memory_min_relevance: float = 0.12
    memory_dedup_threshold: float = 0.9
    short_term_messages: int = 12

    # auth / limits
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24 * 7
    bcrypt_rounds: int = 12
    rate_limit_per_minute: int = 120

    @field_validator("secret_key")
    @classmethod
    def _fill_secret(cls, v: str) -> str:
        return v or secrets.token_urlsafe(48)

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")


@lru_cache
def get_settings() -> Settings:
    return Settings()
