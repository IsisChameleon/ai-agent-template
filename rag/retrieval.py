"""Retrieval port + a dependency-free in-memory adapter, kept only so the
golden-set retrieval eval pattern is ready to go. If the take-home needs real
RAG, swap InMemoryRetriever for a ChromaDB/pgvector adapter behind the same
Protocol -- the eval in evals/run_retrieval_eval.py works unchanged."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel


class Chunk(BaseModel):
    id: str
    text: str


class Retriever(Protocol):
    def search(self, query: str, *, limit: int = 5) -> list[Chunk]: ...


class InMemoryRetriever(Retriever):
    """Scores by naive term overlap with the query -- enough to make ranking
    observable and the eval harness real. Subclasses the Retriever Protocol
    explicitly so the type checker verifies conformance here, not at first
    use site."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks

    def search(self, query: str, *, limit: int = 5) -> list[Chunk]:
        query_tokens = set(query.casefold().split())
        scored = [
            (len(query_tokens & set(chunk.text.casefold().split())), chunk)
            for chunk in self._chunks
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [chunk for score, chunk in scored[:limit] if score > 0]
