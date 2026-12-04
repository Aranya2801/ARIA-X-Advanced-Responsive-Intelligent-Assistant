"""Very small lexicon-based tone detector.

Only used to nudge the reply style (shorter and calmer when someone is
frustrated). It is not emotion recognition and I don't claim it is; text
alone is a weak signal and this is a word list.
"""
import re

_LEX = {
    "frustrated": r"\b(ugh+|annoy\w*|frustrat\w*|stupid|useless|not working|doesn'?t work|again\?|wtf|hate this)\b",
    "stressed": r"\b(stress\w*|anxious|worried|overwhelm\w*|panic\w*|deadline|exhausted|tired)\b",
    "sad": r"\b(sad|upset|lonely|down|depress\w*|miss (him|her|them)|cry\w*)\b",
    "happy": r"\b(awesome|great|amazing|yay|love it|excited|happy|thanks?|thank you|perfect)\b",
}
_RX = {k: re.compile(v, re.I) for k, v in _LEX.items()}

STYLE_HINT = {
    "frustrated": "The user sounds frustrated. Be brief, skip pleasantries, get to the fix.",
    "stressed": "The user sounds stressed. Be calm and concrete, keep it short.",
    "sad": "The user sounds low. Be warm and gentle; don't lecture.",
    "happy": "",
    "neutral": "",
}


def detect_tone(text: str) -> str:
    hits = {k: len(rx.findall(text)) for k, rx in _RX.items()}
    hits = {k: v for k, v in hits.items() if v}
    if not hits:
        return "neutral"
    if text.count("!") >= 2 and "frustrated" not in hits and "happy" not in hits:
        return "frustrated"
    return max(hits, key=hits.get)
