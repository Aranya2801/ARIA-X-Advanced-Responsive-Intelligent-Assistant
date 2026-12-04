"""Text embeddings for memory search.

hashing   feature hashing of stemmed words and bigrams. No download, fast,
          but only matches shared words ("who do I report to" won't find
          "manager is Priya").
wordvec   averaged spaCy word vectors (en_core_web_md, ~40 MB). Matches
          paraphrases somewhat; runs offline once installed.
hybrid    hashing and wordvec concatenated, so cosine = mix of both. Best
          offline option in the eval (docs/report.md).
openai    text-embedding-3-small. Needs a key.
"""
from __future__ import annotations

import hashlib
import re

import httpx
import numpy as np

STOPWORDS = set("""
a an the and or but if of to in on at for with from by as is am are was were be been being
it its this that these those i me my we our you your he she they them his her their do does
did have has had can could would should will shall may might must so just very really please
what which who whom whose when where why how about into than then there here also too
user user's
""".split())  # "user" because stored facts are phrased "User's sister is ..."

def stem(w: str) -> str:
    # Deliberately crude, but consistent: live/lives/lived/living all -> "liv".
    # Dropping the final "e" at the end is what makes that work.
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith(("sses", "shes", "ches", "xes", "zes", "oes")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    for suf in ("ingly", "edly", "ing", "ed", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":
        w = w[:-1]  # stopped -> stopp -> stop
    return w[:-1] if len(w) > 3 and w.endswith("e") else w


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return [stem(w.strip("'")) for w in words if w not in STOPWORDS and len(w) > 1]


def _h(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dim: int = 1024):
        self.dim = dim

    async def embed(self, texts: list[str]) -> np.ndarray:
        return self.embed_sync(texts)

    def embed_sync(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokens(t)
            grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            for g in grams:
                h = _h(g)
                weight = 0.5 if "_" in g else 1.0
                out[i, h % self.dim] += weight if (h >> 63) & 1 else -weight
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, api_key: str, model: str = "text-embedding-3-small",
                 base_url: str = "https://api.openai.com/v1", client: httpx.AsyncClient | None = None):
        self.api_key, self.model, self.base_url = api_key, model, base_url
        self.client = client or httpx.AsyncClient(timeout=20)

    async def embed(self, texts: list[str]) -> np.ndarray:
        r = await self.client.post(
            f"{self.base_url}/embeddings",
            json={"model": self.model, "input": texts},
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        r.raise_for_status()
        vecs = np.array([d["embedding"] for d in r.json()["data"]], dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


class WordVecEmbedder:
    """Mean of spaCy word vectors over content words."""

    name = "wordvec"

    def __init__(self, model: str = "en_core_web_md"):
        import spacy  # optional dependency

        self.nlp = spacy.load(model, disable=["parser", "ner", "lemmatizer", "tagger", "attribute_ruler"])
        self.dim = self.nlp.vocab.vectors_length

    async def embed(self, texts: list[str]) -> np.ndarray:
        return self.embed_sync(texts)

    def embed_sync(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, doc in enumerate(self.nlp.pipe(texts)):
            vecs = [t.vector for t in doc
                    if t.has_vector and t.lower_ not in STOPWORDS and t.is_alpha]
            if vecs:
                v = np.mean(vecs, axis=0)
                out[i] = v / (np.linalg.norm(v) or 1)
        return out


class HybridEmbedder:
    """[sqrt(a) * hashing, sqrt(1-a) * wordvec]. Since both halves are unit
    vectors, cosine of the result = a * lexical + (1 - a) * semantic."""

    name = "hybrid"

    def __init__(self, lexical_weight: float = 0.5, dim: int = 1024):
        self.a = lexical_weight
        self.lex = HashingEmbedder(dim)
        self.sem = WordVecEmbedder()

    async def embed(self, texts: list[str]) -> np.ndarray:
        return self.embed_sync(texts)

    def embed_sync(self, texts: list[str]) -> np.ndarray:
        return np.hstack([np.sqrt(self.a) * self.lex.embed_sync(texts),
                          np.sqrt(1 - self.a) * self.sem.embed_sync(texts)]).astype(np.float32)


def make_embedder(settings):
    backend = settings.embedding_backend
    if backend == "openai" and settings.openai_api_key:
        return OpenAIEmbedder(settings.openai_api_key, base_url=settings.openai_base_url)
    if backend in ("wordvec", "hybrid"):
        try:
            return WordVecEmbedder() if backend == "wordvec" else HybridEmbedder()
        except (ImportError, OSError) as e:
            import logging
            logging.getLogger(__name__).warning(
                "%s embeddings need spaCy + en_core_web_md (%s); using hashing", backend, e)
    return HashingEmbedder(settings.embedding_dim)
