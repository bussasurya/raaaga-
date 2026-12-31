from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import ShlokaEntry


@dataclass
class RetrievalHit:
    entry: ShlokaEntry
    score: float


class CorpusRetriever:
    def __init__(self, entries: list[ShlokaEntry]):
        self.entries = entries
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
        docs = [self._doc_text(entry) for entry in entries]
        self.matrix = self.vectorizer.fit_transform(docs) if docs else None

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        if not query.strip() or self.matrix is None:
            return []

        query_vector = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vector, self.matrix).ravel()
        ranked = sims.argsort()[::-1][:top_k]
        return [
            RetrievalHit(entry=self.entries[index], score=float(sims[index]))
            for index in ranked
            if sims[index] > 0
        ]

    @staticmethod
    def _doc_text(entry: ShlokaEntry) -> str:
        return " ".join(
            [
                entry.record_id,
                entry.source_group,
                entry.devanagari,
                entry.slp1,
                entry.difficulty,
            ]
        )
