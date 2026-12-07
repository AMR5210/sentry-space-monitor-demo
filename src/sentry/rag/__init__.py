"""Retrieval over the event log: a local embedder, a per-space index and time-window plus semantic retrieval."""
from .embedders import Embedder, FastEmbedEmbedder, SentenceTransformerEmbedder, TfidfEmbedder, cosine, get_embedder
from .index import DEFAULT_K, EventIndex, event_text, retrieve

__all__ = [
    "DEFAULT_K",
    "Embedder",
    "EventIndex",
    "FastEmbedEmbedder",
    "SentenceTransformerEmbedder",
    "TfidfEmbedder",
    "cosine",
    "event_text",
    "get_embedder",
    "retrieve",
]
