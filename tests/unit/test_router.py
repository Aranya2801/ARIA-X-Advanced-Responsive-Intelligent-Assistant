from pathlib import Path

import pytest

from aria.nlu.router import DEFAULT_INTENT, HybridRouter, load_tsv, match_rules, normalise

DATA = Path(__file__).resolve().parents[2] / "backend" / "data" / "intents"


@pytest.fixture(scope="module")
def router():
    return HybridRouter.train(*load_tsv(DATA / "train.tsv"), threshold=0.45)


@pytest.mark.parametrize("text,intent", [
    ("remind me to call mom at 7", "task"),
    ("Set a timer for 5 minutes", "task"),
    ("remember that my locker is 42", "memory"),
    ("what do you know about me", "memory"),
    ("forget my old address", "memory"),
    ("Traceback (most recent call last): KeyError", "coding"),
    ("search for flights to goa", "research"),
])
def test_rules(text, intent):
    assert match_rules(normalise(text)) == intent


def test_rules_stay_quiet_on_normal_chat():
    for t in ["how are you", "write me a poem", "plan my week", "what's in this photo"]:
        assert match_rules(normalise(t)) is None


def test_normalise_drops_fillers():
    assert normalise("Um,  so   remind me") == "remind me"


def test_classifier_beats_chance_on_held_out(router):
    texts, labels = load_tsv(DATA / "test.tsv")
    router.threshold = 0.0
    acc = sum(router.route_local(t).intent == y for t, y in zip(texts, labels)) / len(labels)
    assert acc > 0.75  # 8 classes, chance is 0.125


def test_low_confidence_goes_to_default(router):
    router.threshold = 0.99
    d = router.route_local("blorp the flimflam")
    assert d.stage == "default" and d.intent == DEFAULT_INTENT


async def test_without_llm_low_confidence_keeps_best_guess(router):
    router.threshold = 0.99
    d = await router.route("write a python function to add two numbers")
    assert d.stage == "model" and d.intent == "coding"


def test_train_and_test_splits_dont_overlap():
    a, _ = load_tsv(DATA / "train.tsv")
    b, _ = load_tsv(DATA / "test.tsv")
    assert not set(map(normalise, a)) & set(map(normalise, b))
