from datetime import datetime, timedelta, timezone

import numpy as np

from aria.agents.memory_agent import to_second_person
from aria.memory.embeddings import HashingEmbedder, tokens
from aria.memory.extract import extract_facts, forget_target
from aria.memory.scoring import Weights, asks_about_past, recency, score_all, top_k

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder(256)
    a = e.embed_sync(["my car is parked on level 2"])[0]
    b = e.embed_sync(["my car is parked on level 2"])[0]
    assert np.allclose(a, b)
    assert abs(np.linalg.norm(a) - 1) < 1e-5


def test_similar_sentences_score_higher():
    e = HashingEmbedder()
    q, near, far = e.embed_sync(["where did I park the car", "car parked on level 2", "I like mangoes"])
    assert q @ near > q @ far


def test_stemming_is_consistent():
    assert tokens("parked parking") == ["park", "park"]
    assert len(set(tokens("live lives lived living"))) == 1
    assert tokens("User's sister") == ["sister"]


def test_recency_half_life():
    assert recency(NOW - timedelta(hours=10), NOW, 10) == 0.5
    assert recency(NOW, NOW, 10) == 1.0


def test_newer_memory_wins_a_tie():
    vecs = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    q = np.array([1.0, 0.0], dtype=np.float32)
    times = [NOW - timedelta(days=300), NOW - timedelta(days=2)]
    s, _ = score_all(q, vecs, times, [0.8, 0.8], NOW, Weights())
    assert top_k(s, 1) == [1]


def test_past_questions_prefer_older_memory():
    vecs = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    q = np.array([1.0, 0.0], dtype=np.float32)
    times = [NOW - timedelta(days=300), NOW - timedelta(days=2)]
    s, _ = score_all(q, vecs, times, [0.5, 0.5], NOW, Weights(), past=asks_about_past("what was my old flat"))
    assert top_k(s, 1) == [0]


def test_gate_keeps_recency_from_beating_a_clear_match():
    vecs = np.array([[1.0, 0.0], [0.6, 0.8]], dtype=np.float32)  # exact but old, loose but fresh
    q = np.array([1.0, 0.0], dtype=np.float32)
    times = [NOW - timedelta(days=400), NOW]
    s, _ = score_all(q, vecs, times, [0, 0], NOW, Weights(gate=0.0))
    assert top_k(s, 1) == [1]
    s, _ = score_all(q, vecs, times, [0, 0], NOW, Weights(gate=0.8))
    assert top_k(s, 1) == [0]


def test_relevance_floor_blocks_fresh_but_unrelated():
    vecs = np.array([[0.0, 1.0]], dtype=np.float32)
    q = np.array([1.0, 0.0], dtype=np.float32)
    s, _ = score_all(q, vecs, [NOW], [1.0], NOW, Weights())
    assert top_k(s, 3) == []


def test_extract_name_and_location():
    facts = extract_facts("Hi, my name is Rohan and I live in Pune")
    texts = {f.text for f in facts}
    assert "User's name is Rohan" in texts
    assert "User lives in Pune" in texts


def test_questions_are_not_stored():
    assert extract_facts("what's my name?") == []


def test_explicit_note():
    (f,) = extract_facts("remember that my spare key is under the mat")
    assert f.text == "User's spare key is under the mat"
    assert f.importance >= 0.8


def test_forget_target():
    assert forget_target("forget my old phone number") == "old phone number"
    assert forget_target("tell me a joke") is None


def test_second_person():
    assert to_second_person("User's sister is Meera") == "Your sister is Meera"
    assert to_second_person("User lives in Pune") == "You live in Pune"
    assert to_second_person("User is left handed") == "You're left handed"
    assert to_second_person("User doesn't drink coffee") == "You don't drink coffee"
