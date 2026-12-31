"""In-memory cosine similarity vector store and semantic candidate matcher."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from hirelens.core.utils import clamp
from hirelens.matching.base import EmbeddingProvider, MatchResult, ScoreComponent
from hirelens.matching.embeddings import HashingEmbeddingProvider
from hirelens.parsing.base import JobDescription, ResumeDocument


def dot_product(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute dot product between two equal-length float vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}")
    return sum(x * y for x, y in zip(a, b))


def vector_norm(vec: Sequence[float]) -> float:
    """Compute the Euclidean (L2) norm of a vector."""
    return math.sqrt(sum(x * x for x in vec))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity in ``[-1.0, 1.0]`` (returns 0.0 for zero vectors)."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}")
    denom = vector_norm(a) * vector_norm(b)
    if denom == 0.0:
        return 0.0
    return clamp(dot_product(a, b) / denom, -1.0, 1.0)


def euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute L2 distance between two equal-length float vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}")
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


@dataclass
class VectorRecord:
    """Stored embedding vector accompanied by arbitrary filterable metadata."""

    record_id: str
    vector: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VectorSearchHit:
    """Ranked nearest-neighbor search result from ``InMemoryVectorStore``."""

    record_id: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


def _matches_filter(metadata: Mapping[str, Any], flt: Optional[Mapping[str, Any]]) -> bool:
    if not flt:
        return True
    for key, expected in flt.items():
        if metadata.get(key) != expected:
            return False
    return True


class InMemoryVectorStore:
    """Lightweight JSON-persistable vector index supporting cosine similarity search."""

    def __init__(self, dimension: Optional[int] = None) -> None:
        self._dimension = dimension
        self._records: Dict[str, VectorRecord] = {}

    def __len__(self) -> int:
        return len(self._records)

    @property
    def dimension(self) -> Optional[int]:
        return self._dimension

    def upsert(
        self,
        record_id: str,
        vector: Sequence[float],
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Insert or update a vector record while validating consistent dimensionality."""
        vec = [float(x) for x in vector]
        if self._dimension is None:
            self._dimension = len(vec)
        elif len(vec) != self._dimension:
            raise ValueError(f"Expected dimension {self._dimension}, got {len(vec)}")
        self._records[record_id] = VectorRecord(
            record_id=record_id,
            vector=vec,
            metadata=dict(metadata or {}),
        )

    def upsert_batch(self, items: Sequence[tuple[str, Sequence[float], Optional[Mapping[str, Any]]]]) -> None:
        for record_id, vector, metadata in items:
            self.upsert(record_id, vector, metadata)

    def get(self, record_id: str) -> Optional[VectorRecord]:
        return self._records.get(record_id)

    def delete(self, record_id: str) -> bool:
        return self._records.pop(record_id, None) is not None

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 10,
        metadata_filter: Optional[Mapping[str, Any]] = None,
        min_score: float = -1.0,
    ) -> List[VectorSearchHit]:
        """Return top-k records ranked by descending cosine similarity."""
        if not self._records:
            return []
        hits: List[VectorSearchHit] = []
        for record in self._records.values():
            if not _matches_filter(record.metadata, metadata_filter):
                continue
            sim = cosine_similarity(query_vector, record.vector)
            if sim >= min_score:
                hits.append(VectorSearchHit(record_id=record.record_id, score=round(sim, 4), metadata=dict(record.metadata)))
        hits.sort(key=lambda h: (-h.score, h.record_id))
        return hits[: max(0, top_k)]

    def save(self, path: str | Path) -> None:
        """Persist vectors and metadata to a JSON file."""
        payload = {
            "dimension": self._dimension,
            "records": [
                {"record_id": rec.record_id, "vector": rec.vector, "metadata": rec.metadata}
                for rec in self._records.values()
            ],
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "InMemoryVectorStore":
        """Load a vector store previously saved with ``save()``."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls(dimension=payload.get("dimension"))
        for entry in payload.get("records", []):
            store.upsert(entry["record_id"], entry["vector"], entry.get("metadata"))
        return store


class VectorMatcher:
    """Semantic ``CandidateMatcher`` scoring candidates via cosine similarity."""

    name = "vector_cosine"

    def __init__(
        self,
        provider: Optional[EmbeddingProvider] = None,
        store: Optional[InMemoryVectorStore] = None,
    ) -> None:
        self.provider: EmbeddingProvider = provider or HashingEmbeddingProvider()
        self.store = store or InMemoryVectorStore(dimension=self.provider.dimension)

    def index_resume(self, resume: ResumeDocument) -> None:
        """Embed and store a resume vector for fast repeated job searches."""
        self.store.upsert(
            resume.candidate_id,
            self.provider.embed(resume.raw_text),
            metadata={"seniority": resume.seniority_level, "name": resume.contacts.full_name},
        )

    def score(self, resume: ResumeDocument, job: JobDescription) -> MatchResult:
        """Compute a ``[0, 1]`` similarity score between ``resume`` and ``job``."""
        existing = self.store.get(resume.candidate_id)
        cand_vec = existing.vector if existing is not None else self.provider.embed(resume.raw_text)
        job_vec = self.provider.embed(job.raw_text)
        raw_cos = cosine_similarity(cand_vec, job_vec)
        normalized = clamp(raw_cos, 0.0, 1.0)
        component = ScoreComponent(
            name="semantic_cosine",
            score=round(normalized, 4),
            weight=1.0,
            explanation=f"Cosine similarity {raw_cos:.3f} across {self.provider.dimension}-dim embeddings.",
        )
        return MatchResult(
            candidate_id=resume.candidate_id,
            job_id=job.job_id,
            overall_score=round(normalized, 4),
            matcher_name=self.name,
            components=[component],
            metadata={"raw_cosine": round(raw_cos, 4), "dimension": self.provider.dimension},
        )
