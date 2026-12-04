def chat(client, headers, msg, session="s1"):
    r = client.post("/api/chat", json={"message": msg, "session_id": session}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["llm"] == ["offline"]
    assert r.headers["x-content-type-options"] == "nosniff"


def test_register_login_and_auth_required(client, auth):
    assert client.get("/api/users/me").status_code == 401
    r = client.post("/api/auth/login", json={"email": "test@example.com", "password": "hunter2hunter2"})
    assert r.status_code == 200
    bad = client.post("/api/auth/login", json={"email": "test@example.com", "password": "nopenopenope"})
    assert bad.status_code == 401
    dup = client.post("/api/auth/register", json={"email": "TEST@example.com", "password": "hunter2hunter2"})
    assert dup.status_code == 409


def test_onboarding_greeting_flow(client, auth):
    headers, _ = auth
    g = client.get("/api/greeting", headers=headers).json()
    assert g["needs_name"] and "your name" in g["text"]
    r = client.patch("/api/users/me", json={"display_name": "aranya ghosh"}, headers=headers).json()
    assert r["user"]["display_name"] == "Aranya Ghosh"
    assert "Aranya Ghosh" in r["greeting"]
    g = client.get("/api/greeting", headers=headers).json()
    assert not g["needs_name"] and "Aranya Ghosh" in g["text"]


def test_memory_write_then_recall(client, auth):
    headers, _ = auth
    out = chat(client, headers, "remember that my car is parked on level 2")
    assert out["intent"] == "memory"
    assert out["saved"][0]["action"] == "insert"
    out = chat(client, headers, "where is my car parked?", session="s2")
    assert any("level 2" in m for m in out["memories_used"])
    mems = client.get("/api/memories", headers=headers).json()
    assert len(mems) == 1


def test_new_home_replaces_old(client, auth):
    headers, _ = auth
    chat(client, headers, "I live in Bhubaneswar")
    chat(client, headers, "I moved to Pune last month")
    mems = client.get("/api/memories", headers=headers).json()
    homes = [m for m in mems if "lives in" in m["text"]]
    assert [m["text"] for m in homes] == ["User lives in Pune"]
    assert homes[0]["display"] == "You live in Pune"


def test_passive_name_learning(client, auth):
    headers, _ = auth
    chat(client, headers, "hey, my name is Rohan")
    assert client.get("/api/users/me", headers=headers).json()["display_name"] == "Rohan"
    out = chat(client, headers, "what's my name?")
    assert "Rohan" in out["reply"]


def test_forget(client, auth):
    headers, _ = auth
    chat(client, headers, "remember that my wifi password is on the fridge")
    out = chat(client, headers, "forget my wifi password")
    assert out["forgotten"]
    assert client.get("/api/memories", headers=headers).json() == []


def test_tasks_via_chat(client, auth):
    headers, _ = auth
    out = chat(client, headers, "remind me to call the plumber in 2 hours")
    assert out["intent"] == "task" and out["due_at"]
    chat(client, headers, "add buy eggs to my to do list")
    tasks = client.get("/api/tasks", headers=headers).json()
    assert {t["title"] for t in tasks} == {"Call the plumber", "Buy eggs"}
    out = chat(client, headers, "what's on my to do list")
    assert "2 open tasks" in out["reply"]
    chat(client, headers, "mark the plumber task as done")
    assert [t["title"] for t in client.get("/api/tasks", headers=headers).json()] == ["Buy eggs"]


def test_reminder_uses_client_timezone(client, auth):
    headers, _ = auth
    r = client.post("/api/chat", json={"message": "remind me to call mom tomorrow at 7 pm",
                                       "tz": "Asia/Kolkata"}, headers=headers).json()
    assert r["due_at"].endswith("19:00:00+05:30")


def test_offline_answers_simple_things(client, auth):
    headers, _ = auth
    assert "14" in chat(client, headers, "what is 2 + 3 * 4")["reply"]
    out = chat(client, headers, "explain quantum entanglement")
    assert out["provider"] == "offline" and "offline mode" in out["reply"]


def test_vision_without_provider(client, auth):
    headers, _ = auth
    img = "data:image/png;base64,iVBORw0KGgo="
    r = client.post("/api/chat", json={"message": "what is this", "images": [img]}, headers=headers).json()
    assert r["intent"] == "vision" and "key" in r["reply"]


def test_websocket_stream(client, auth):
    _, token = auth
    with client.websocket_connect(f"/ws/chat?token={token}") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"text": "hello"})
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] == "done":
                break
    assert events[0]["type"] == "route"
    assert "".join(e["text"] for e in events if e["type"] == "token").startswith("Hello")


def test_websocket_rejects_bad_token(client):
    import pytest
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/chat?token=nope") as ws:
            ws.receive_json()


def test_router_explain(client, auth):
    headers, _ = auth
    r = client.get("/api/router/explain", params={"text": "plan a trip to goa"}, headers=headers).json()
    assert r["intent"] == "planning"


def test_voice_falls_back_to_browser(client, auth):
    headers, _ = auth
    assert client.get("/api/voice/capabilities").json() == {"stt": "browser", "tts": "browser"}
    assert client.post("/api/voice/speak", json={"text": "hi"}, headers=headers).status_code == 204


def test_metrics(client):
    assert b"aria_requests_total" in client.get("/metrics").content
