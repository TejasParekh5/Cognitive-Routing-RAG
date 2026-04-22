from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .personas import BOT_PERSONAS, Persona, persona_embedding_text


@dataclass(frozen=True)
class RouteResult:
    bot_id: str
    bot_name: str
    similarity: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class StoredVector:
    bot_id: str
    bot_name: str
    vector: np.ndarray


class InMemoryVectorStore:
    """Small in-memory vector store used to simulate pgvector behavior."""

    def __init__(self):
        self._items: List[StoredVector] = []

    def add(self, item: StoredVector) -> None:
        self._items.append(item)

    def all(self) -> List[StoredVector]:
        return list(self._items)


class PersonaRouter:
    """Vector router that maps a post to one or more personas."""

    def __init__(self, personas: Optional[Dict[str, Persona]] = None):
        self.personas = personas or BOT_PERSONAS
        self._ordered_personas = list(self.personas.values())

        corpus = [persona_embedding_text(p) for p in self._ordered_personas]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), stop_words="english")
        persona_matrix = self._vectorizer.fit_transform(corpus)

        self._store = InMemoryVectorStore()
        for persona, row in zip(self._ordered_personas, persona_matrix):
            self._store.add(
                StoredVector(
                    bot_id=persona.bot_id,
                    bot_name=persona.name,
                    vector=row.toarray()[0],
                )
            )

    def route_post_to_bots(
        self,
        post_content: str,
        threshold: float = 0.85,
        top_k: Optional[int] = None,
    ) -> List[RouteResult]:
        if not post_content or not post_content.strip():
            return []

        post_vector = self._vectorizer.transform([post_content]).toarray()
        persona_vectors = np.array([item.vector for item in self._store.all()])
        scores = cosine_similarity(post_vector, persona_vectors)[0]

        stored_items = self._store.all()

        ranked = sorted(
            [
                RouteResult(
                    bot_id=item.bot_id,
                    bot_name=item.bot_name,
                    similarity=float(np.round(score, 4)),
                )
                for item, score in zip(stored_items, scores)
            ],
            key=lambda item: item.similarity,
            reverse=True,
        )

        matches = [item for item in ranked if item.similarity >= threshold]
        if top_k is not None:
            matches = matches[:top_k]

        return matches


_default_router = PersonaRouter()


def route_post_to_bots(
    post_content: str,
    threshold: float = 0.85,
    top_k: Optional[int] = None,
) -> List[Dict[str, object]]:
    return [
        result.to_dict()
        for result in _default_router.route_post_to_bots(
            post_content=post_content,
            threshold=threshold,
            top_k=top_k,
        )
    ]
