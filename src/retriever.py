"""
Temporal & version-aware vector retriever for Case Study 86.
Handles current vs. historical vs. comparative circular resolution and
suppresses 140-society directory noise during general policy queries.
"""

import re
from dataclasses import dataclass
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import settings

COMPARATIVE_PATTERN = re.compile(
    r"\b(still valid|replaced|changed|supersede|superseded|difference between|compare|revoked)\b",
    re.IGNORECASE,
)
HISTORICAL_PATTERN = re.compile(
    r"\b(last year|previous year|in 2023|in 2022|2023-08|2022-04|previously|used to|old rule|earlier schedule|last fiscal)\b",
    re.IGNORECASE,
)
DIRECTORY_PATTERN = re.compile(
    r"\b(vdcs-\d+|directory|which block|tanker route|chilling centre|bmc capacity|ifsc|society list)\b",
    re.IGNORECASE,
)


@dataclass
class RetrievedChunk:
    source_num: int
    chunk_id: str
    text: str
    similarity: float
    metadata: dict[str, Any]


@dataclass
class RetrievalResult:
    query: str
    intent: str
    chunks: list[RetrievedChunk]
    max_similarity: float


def detect_temporal_intent(query: str) -> str:
    """Classify query temporal intent as 'current', 'historical', or 'comparative'."""
    if COMPARATIVE_PATTERN.search(query):
        return "comparative"
    if HISTORICAL_PATTERN.search(query):
        return "historical"
    return "current"


def is_directory_query(query: str) -> bool:
    """Detect whether the user is asking about specific village society directory rows."""
    return bool(DIRECTORY_PATTERN.search(query))


class VectorRetriever:
    """ChromaDB + BGE-small retriever with version filtering and similarity normalization."""

    def __init__(self):
        self._client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        self._collection = self._client.get_collection(settings.collection_name)
        self._embedder = SentenceTransformer(settings.embedding_model)

    def _query_collection(self, query_vec: list[float], n_results: int, where: dict[str, Any] | None) -> list[tuple[str, str, float, dict[str, Any]]]:
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_vec],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        res = self._collection.query(**kwargs)
        ids = res["ids"][0] if res["ids"] else []
        docs = res["documents"][0] if res["documents"] else []
        metas = res["metadatas"][0] if res["metadatas"] else []
        dists = res["distances"][0] if res["distances"] else []

        items = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            similarity = max(0.0, 1.0 - float(dist))
            items.append((cid, doc, similarity, meta))
        return items

    def retrieve(self, query: str, top_k: int | None = None, intent_override: str | None = None) -> RetrievalResult:
        k = top_k or settings.top_k
        intent = intent_override or detect_temporal_intent(query)
        dir_query = is_directory_query(query)

        query_vec = self._embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].tolist()

        if intent == "current":
            where = {"is_active": True} if dir_query else {"$and": [{"is_active": True}, {"is_directory_card": False}]}
            raw_items = self._query_collection(query_vec, n_results=k, where=where)

        elif intent == "historical":
            hist_where = {"is_active": False} if dir_query else {"$and": [{"is_active": False}, {"is_directory_card": False}]}
            hist_items = self._query_collection(query_vec, n_results=k, where=hist_where)
            # Also check active rules in case the query references unchanged bylaws alongside historical framing
            if not hist_items or hist_items[0][2] < 0.45:
                active_where = {"is_active": True} if dir_query else {"$and": [{"is_active": True}, {"is_directory_card": False}]}
                active_items = self._query_collection(query_vec, n_results=max(2, k // 2), where=active_where)
                seen = {item[0] for item in hist_items}
                merged = list(hist_items) + [it for it in active_items if it[0] not in seen]
                merged.sort(key=lambda x: x[2], reverse=True)
                raw_items = merged[:k]
            else:
                raw_items = hist_items

        else:  # comparative
            where = None if dir_query else {"is_directory_card": False}
            raw_items = self._query_collection(query_vec, n_results=k, where=where)

        chunks = [
            RetrievedChunk(
                source_num=idx + 1,
                chunk_id=cid,
                text=doc,
                similarity=round(sim, 4),
                metadata=meta,
            )
            for idx, (cid, doc, sim, meta) in enumerate(raw_items)
        ]

        max_sim = max((c.similarity for c in chunks), default=0.0)
        return RetrievalResult(query=query, intent=intent, chunks=chunks, max_similarity=max_sim)

