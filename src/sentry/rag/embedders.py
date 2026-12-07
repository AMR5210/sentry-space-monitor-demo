"""Local text embedders for retrieval.

get_embedder("auto") tries, in order: fastembed (ONNX, BAAI/bge-small-en-v1.5), sentence-transformers
(all-MiniLM-L6-v2) and a dependency-free TF-IDF. The first one that loads wins, and its `name` says which, so a
report can state what was really used. All vectors are unit length, so cosine similarity is a dot product.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
SENTENCE_TRANSFORMERS_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be but by for from has have in into is it its of on or that the their then there this to was were with".split()
)


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def fresh(self) -> "Embedder":
        """An embedder that has not seen any documents. Stateless embedders return themselves."""
        ...


def _unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else vector


def cosine(a: list[float], b: list[float]) -> float:
    """Dot product; equals cosine similarity for the unit vectors the embedders return (0.0 for a zero vector)."""
    return sum(x * y for x, y in zip(a, b))


class TfidfEmbedder:
    """Dependency-free TF-IDF over the documents it is given (sublinear tf, smoothed idf, L2 normalised).

    It is fitted on the first `embed_documents` call, so an index must give each space its own instance (`fresh`).
    Words outside that vocabulary are ignored in queries, so it ranks by shared words, not by meaning.
    """

    name = "tfidf"

    def __init__(self) -> None:
        self._idf: dict[str, float] = {}
        self._index: dict[str, int] = {}

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * len(self._index)
        for token, count in Counter(self._tokens(text)).items():
            if token in self._index:
                vec[self._index[token]] = (1.0 + math.log(count)) * self._idf[token]
        return _unit(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        docs = [set(self._tokens(t)) for t in texts]
        df = Counter(token for d in docs for token in d)
        vocabulary = sorted(df)
        self._index = {t: i for i, t in enumerate(vocabulary)}
        n = len(texts)
        self._idf = {t: math.log((1 + n) / (1 + df[t])) + 1.0 for t in vocabulary}
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def fresh(self) -> "TfidfEmbedder":
        return TfidfEmbedder()


class FastEmbedEmbedder:
    """BAAI/bge-small-en-v1.5 through fastembed (ONNX, CPU). Needs `pip install -e ".[rag]"` and a one-time model download.

    BGE models are trained to see their instruction in front of a search query (and nothing in front of documents). fastembed
    0.9.0 does not add it: TextEmbedding.query_embed reaches OnnxTextEmbedding, which does not override it, so the base class
    runs a plain embed(query). So this class adds the instruction to queries, once, and never to documents.
    """

    def __init__(self, model_name: str = FASTEMBED_MODEL, query_prefix: str | None = None) -> None:
        from fastembed import TextEmbedding  # imported here so the package works without it

        self._model = TextEmbedding(model_name=model_name)
        self.name = f"fastembed:{model_name}"
        self.query_prefix = (BGE_QUERY_INSTRUCTION if model_name.startswith("BAAI/bge-") else "") if query_prefix is None else query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_unit(v.tolist()) for v in self._model.embed(texts)]  # documents are never prefixed

    def embed_query(self, text: str) -> list[float]:
        if self.query_prefix and not text.startswith(self.query_prefix):  # never prefix twice
            text = self.query_prefix + text
        return _unit(next(iter(self._model.query_embed([text]))).tolist())

    def fresh(self) -> "FastEmbedEmbedder":
        return self


class SentenceTransformerEmbedder:
    """all-MiniLM-L6-v2 through sentence-transformers (needs torch; the heavier fallback)."""

    def __init__(self, model_name: str = SENTENCE_TRANSFORMERS_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.name = f"sentence-transformers:{model_name}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_unit(v.tolist()) for v in self._model.encode(texts)]

    def embed_query(self, text: str) -> list[float]:
        return _unit(self._model.encode([text])[0].tolist())

    def fresh(self) -> "SentenceTransformerEmbedder":
        return self


_BUILDERS = {
    "fastembed": FastEmbedEmbedder,
    "sentence-transformers": SentenceTransformerEmbedder,
    "tfidf": TfidfEmbedder,
}


def get_embedder(name: str = "auto") -> Embedder:
    """The named embedder, or with "auto" the first of fastembed, sentence-transformers, tfidf that loads."""
    if name != "auto":
        if name not in _BUILDERS:
            raise ValueError(f"Unknown embedder '{name}'. Choose from: auto, {', '.join(_BUILDERS)}")
        return _BUILDERS[name]()
    for builder in (FastEmbedEmbedder, SentenceTransformerEmbedder):
        try:
            return builder()
        except Exception:  # missing package, no network for the model download, unsupported platform ...
            continue
    return TfidfEmbedder()
