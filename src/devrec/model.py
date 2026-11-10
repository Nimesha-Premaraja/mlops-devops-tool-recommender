"""TF-IDF retrieval recommender: simple, fast, explainable, no GPU needed."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .catalog import Tool


@dataclass
class Recommendation:
    name: str
    category: str
    score: float
    description: str
    open_source: bool
    matched_terms: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


class Recommender:
    def __init__(self, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=ngram_range,
            sublinear_tf=True,
            lowercase=True,
        )
        self.tools: list[Tool] = []
        self.matrix = None
        self.metadata: dict = {}

    def fit(self, tools: list[Tool]) -> "Recommender":
        if not tools:
            raise ValueError("Cannot train on an empty catalog")
        self.tools = tools
        self.matrix = self.vectorizer.fit_transform([t.document() for t in tools])
        return self

    def recommend(self, task: str, k: int = 3, category: str | None = None,
                  open_source_only: bool = False, min_score: float = 0.0) -> list[Recommendation]:
        if self.matrix is None:
            raise RuntimeError("Model is not trained")
        query_vec = self.vectorizer.transform([task])
        scores = cosine_similarity(query_vec, self.matrix).ravel()

        vocab = self.vectorizer.get_feature_names_out()
        query_terms = set(vocab[query_vec.nonzero()[1]])

        results = []
        for idx in np.argsort(-scores):
            tool, score = self.tools[idx], float(scores[idx])
            if score <= min_score:
                break
            if category and tool.category != category:
                continue
            if open_source_only and not tool.open_source:
                continue
            tool_terms = set(vocab[self.matrix[idx].nonzero()[1]])
            matched = sorted(query_terms & tool_terms, key=len, reverse=True)[:5]
            results.append(Recommendation(tool.name, tool.category, round(score, 3),
                                          tool.description, tool.open_source, matched))
            if len(results) >= k:
                break
        return results

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "Recommender":
        return joblib.load(path)
