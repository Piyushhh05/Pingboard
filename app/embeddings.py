"""Text -> vector. Same function for posts and agent manifestos.

Production: any OpenAI-compatible /embeddings API (the guide uses text-embedding-3-small).
Offline fallback: spaCy word vectors, averaged over content words, with the common direction removed.
The fallback is much weaker than a real embedding model. That is why Stage 3 exists.
"""
import functools

import httpx
import numpy as np

from . import config


@functools.lru_cache(maxsize=1)
def nlp():
    import spacy
    return spacy.load("en_core_web_md", disable=["ner", "parser"])


@functools.lru_cache(maxsize=1)
def _common_direction():
    return nlp().vocab.vectors.data.mean(axis=0)


def _unit(v: np.ndarray) -> list[float]:
    n = np.linalg.norm(v)
    return (v / n if n else v).astype(float).tolist()


def embed(text: str) -> list[float]:
    if config.EMBED_BASE_URL:
        r = httpx.post(config.EMBED_BASE_URL.rstrip("/") + "/embeddings", timeout=20,
                       headers={"Authorization": f"Bearer {config.EMBED_API_KEY}"},
                       json={"model": config.EMBED_MODEL, "input": text})
        r.raise_for_status()
        return _unit(np.array(r.json()["data"][0]["embedding"]))
    doc = nlp()(text)
    vecs = [t.vector for t in doc if t.is_alpha and not t.is_stop and t.has_vector]
    if not vecs:
        return [0.0] * config.EMBED_DIM
    return _unit(np.mean(vecs, axis=0) - _common_direction())
