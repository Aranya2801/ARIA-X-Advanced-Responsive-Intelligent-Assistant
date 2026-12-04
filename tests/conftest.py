import pytest
from fastapi.testclient import TestClient

from aria.config import Settings


@pytest.fixture
def settings(tmp_path):
    # offline provider only, no network, throwaway database
    return Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        llm_providers=["offline"],
        openai_api_key="",
        anthropic_api_key="",
        elevenlabs_api_key="",
        research_enabled=False,
        router_model_path=tmp_path / "router.joblib",
        bcrypt_rounds=4,
        rate_limit_per_minute=10_000,
        secret_key="test-secret-key-that-is-long-enough-for-hs256",
    )


@pytest.fixture
def client(settings):
    from main import create_app

    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def auth(client):
    r = client.post("/api/auth/register", json={"email": "test@example.com", "password": "hunter2hunter2"})
    assert r.status_code == 201, r.text
    token = r.json()["token"]
    return {"Authorization": f"Bearer {token}"}, token
