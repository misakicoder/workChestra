from __future__ import annotations

import re
from typing import Protocol

from workchestra.core.models import MemoryRecord, MemoryType


class MemoryReader(Protocol):
    def list_memories(self, memory_type: MemoryType | None = None) -> list[MemoryRecord]: ...


class KeywordMemoryRetriever:
    STOP_WORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "with",
    }
    def __init__(self, store: MemoryReader) -> None:
        self.store = store

    def search(
        self, query: str, *, limit: int = 5,
        memory_types: list[MemoryType] | None = None,
    ) -> list[MemoryRecord]:
        query_terms = self._terms(query)
        allowed = set(memory_types) if memory_types else None
        scored = []
        for memory in self.store.list_memories():
            if allowed is not None and memory.type not in allowed:
                continue
            terms = self._terms(memory.content)
            score = len(query_terms & terms)
            if score:
                scored.append((score, memory.updated_at, memory))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    @staticmethod
    def _terms(text: str) -> set[str]:
        return {
            term.lower() for term in re.findall(r"[\w\-]+", text, re.UNICODE)
            if term.lower() not in KeywordMemoryRetriever.STOP_WORDS
        }
