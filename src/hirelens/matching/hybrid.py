"""Hybrid candidate retrieval using weighted Reciprocal Rank Fusion (RRF).

Combines lexical (keyword/BM25-style) and semantic (embedding cosine similarity)
retrieval channels without requiring raw score scales to be calibrated against
one another.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Mapping, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#._-]*")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "with",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase and tokenize text, removing common English stopwords."""
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length numeric vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector dimension mismatch: {len(vec_a)} != {len(vec_b)}")
    if not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass(frozen=True)
class CandidateDocument:
    """Searchable representation of a candidate profile."""

    candidate_id: str
    text: str
    embedding: tuple[float, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalResult:
    """Ranked candidate result produced by a single channel or hybrid fusion."""

    candidate_id: str
    score: float
    normalized_score: float
    channel_ranks: dict[str, int]
    channel_scores: dict[str, float]


@dataclass(frozen=True)
class RRFConfig:
    """Configuration for weighted Reciprocal Rank Fusion."""

    k: int = 60
    channel_weights: dict[str, float] = field(
        default_factory=lambda: {"lexical": 0.45, "semantic": 0.55}
    )
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    min_score: float = 0.0

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("RRF smoothing constant k must be >= 1")
        if self.bm25_k1 <= 0.0:
            raise ValueError("bm25_k1 must be > 0")
        if not 0.0 <= self.bm25_b <= 1.0:
            raise ValueError("bm25_b must be in [0, 1]")


class BM25Index:
    """Lightweight in-memory Okapi BM25 lexical scorer over candidate documents."""

    def __init__(self, documents: Sequence[CandidateDocument], k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._doc_tokens: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}
        doc_freq: Counter[str] = Counter()

        for doc in documents:
            tokens = tokenize(doc.text)
            counts = Counter(tokens)
            self._doc_tokens[doc.candidate_id] = counts
            self._doc_lengths[doc.candidate_id] = len(tokens)
            for term in counts:
                doc_freq[term] += 1

        self._num_docs = len(documents)
        self._avg_len = (
            sum(self._doc_lengths.values()) / self._num_docs if self._num_docs else 0.0
        )
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self._num_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }

    def score_query(self, query_text: str) -> list[tuple[str, float]]:
        """Return candidate IDs ranked by descending BM25 score."""
        if not self._num_docs:
            return []
        query_terms = tokenize(query_text)
        if not query_terms:
            return []

        scores: list[tuple[str, float]] = []
        avg_len = self._avg_len or 1.0
        for cid, counts in self._doc_tokens.items():
            dl = self._doc_lengths[cid]
            denom_base = self._k1 * (1.0 - self._b + self._b * (dl / avg_len))
            total = 0.0
            for term in query_terms:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                total += idf * ((tf * (self._k1 + 1.0)) / (tf + denom_base))
            if total > 0.0:
                scores.append((cid, total))

        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[tuple[str, float]]],
    config: RRFConfig | None = None,
    top_k: int | None = None,
) -> list[RetrievalResult]:
    """Fuse multiple ranked candidate lists with weighted Reciprocal Rank Fusion.

    Each ranking maps ``channel_name -> [(candidate_id, raw_score), ...]`` ordered
    best-first. Duplicate candidate IDs within a channel keep their highest rank.
    """
    cfg = config or RRFConfig()
    fused_scores: dict[str, float] = {}
    channel_ranks: dict[str, dict[str, int]] = {}
    channel_scores: dict[str, dict[str, float]] = {}

    for channel, items in rankings.items():
        weight = cfg.channel_weights.get(channel, 1.0)
        if weight <= 0.0:
            continue
        seen: set[str] = set()
        rank = 0
        for candidate_id, raw_score in items:
            if candidate_id in seen:
                continue
            seen.add(candidate_id)
            rank += 1
            contribution = weight / (cfg.k + rank)
            fused_scores[candidate_id] = fused_scores.get(candidate_id, 0.0) + contribution
            channel_ranks.setdefault(candidate_id, {})[channel] = rank
            channel_scores.setdefault(candidate_id, {})[channel] = round(float(raw_score), 6)

    if not fused_scores:
        return []

    max_theoretical = sum(
        cfg.channel_weights.get(ch, 1.0) / (cfg.k + 1)
        for ch, items in rankings.items()
        if items and cfg.channel_weights.get(ch, 1.0) > 0.0
    )
    norm_denom = max_theoretical if max_theoretical > 0.0 else max(fused_scores.values())

    results = [
        RetrievalResult(
            candidate_id=cid,
            score=round(score, 6),
            normalized_score=round(min(1.0, score / norm_denom), 6),
            channel_ranks=channel_ranks[cid],
            channel_scores=channel_scores[cid],
        )
        for cid, score in fused_scores.items()
        if score >= cfg.min_score
    ]
    results.sort(key=lambda r: (-r.score, r.candidate_id))
    return results[:top_k] if top_k is not None else results


class HybridRetriever:
    """Hybrid retriever fusing BM25 lexical search and cosine vector search."""

    def __init__(self, documents: Sequence[CandidateDocument], config: RRFConfig | None = None) -> None:
        self._config = config or RRFConfig()
        self._docs = {doc.candidate_id: doc for doc in documents}
        self._bm25 = BM25Index(documents, k1=self._config.bm25_k1, b=self._config.bm25_b)

    def retrieve(
        self,
        query_text: str,
        query_embedding: Sequence[float] = (),
        top_k: int = 20,
        extra_rankings: Mapping[str, Sequence[tuple[str, float]]] | None = None,
    ) -> list[RetrievalResult]:
        """Run lexical and semantic retrieval and return RRF-fused results."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        rankings: dict[str, Sequence[tuple[str, float]]] = {}
        lexical = self._bm25.score_query(query_text)
        if lexical:
            rankings["lexical"] = lexical

        if query_embedding:
            semantic: list[tuple[str, float]] = []
            for cid, doc in self._docs.items():
                if not doc.embedding or len(doc.embedding) != len(query_embedding):
                    continue
                sim = cosine_similarity(query_embedding, doc.embedding)
                if sim > 0.0:
                    semantic.append((cid, sim))
            semantic.sort(key=lambda item: (-item[1], item[0]))
            if semantic:
                rankings["semantic"] = semantic

        if extra_rankings:
            for name, ranked_list in extra_rankings.items():
                if ranked_list:
                    rankings[name] = ranked_list

        return reciprocal_rank_fusion(rankings, config=self._config, top_k=top_k)
