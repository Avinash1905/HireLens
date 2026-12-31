"""Deterministic pure-stdlib signed feature-hashing text embedding provider."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from hirelens.matching.bm25 import tokenize_text


@dataclass(frozen=True)
class HashingEmbeddingConfig:
    """Configuration controlling the hashing trick embedding projection."""

    dimension: int = 384
    word_ngram_range: Tuple[int, int] = (1, 2)
    char_ngram_size: Optional[int] = 4
    char_weight: float = 0.25
    sublinear_tf: bool = True
    normalize: bool = True

    def __post_init__(self) -> None:
        if self.dimension < 16:
            raise ValueError("dimension must be >= 16")
        low, high = self.word_ngram_range
        if low < 1 or high < low:
            raise ValueError("Invalid word_ngram_range")


def _signed_hash(feature: str, dimension: int) -> Tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "little", signed=False)
    bucket = raw % dimension
    sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
    return bucket, sign


def _word_ngrams(tokens: Sequence[str], low: int, high: int) -> List[str]:
    grams: List[str] = []
    n_tokens = len(tokens)
    for size in range(low, high + 1):
        for idx in range(0, n_tokens - size + 1):
            grams.append("w:" + "_".join(tokens[idx : idx + size]))
    return grams


def _char_ngrams(tokens: Sequence[str], size: int) -> List[str]:
    grams: List[str] = []
    for token in tokens:
        if len(token) < size:
            continue
        padded = f"<{token}>"
        for idx in range(0, len(padded) - size + 1):
            grams.append("c:" + padded[idx : idx + size])
    return grams


def l2_normalize(vector: List[float]) -> List[float]:
    """Scale ``vector`` to unit L2 norm (returns zeros if norm is 0)."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


class HashingEmbeddingProvider:
    """Deterministic local embedder implementing ``EmbeddingProvider`` via BLAKE2b hashing."""

    def __init__(self, config: Optional[HashingEmbeddingConfig] = None) -> None:
        self.config = config or HashingEmbeddingConfig()
        self.dimension = self.config.dimension
        self._idf: Dict[str, float] = {}

    def _extract_features(self, text: str) -> Counter[str]:
        tokens = tokenize_text(text)
        features = Counter(
            _word_ngrams(tokens, self.config.word_ngram_range[0], self.config.word_ngram_range[1])
        )
        if self.config.char_ngram_size and self.config.char_weight > 0:
            for gram in _char_ngrams(tokens, self.config.char_ngram_size):
                features[gram] += 1
        return features

    def fit_idf(self, corpus: Iterable[str]) -> "HashingEmbeddingProvider":
        """Optionally learn smooth IDF weights from a corpus of resumes and JDs."""
        doc_freq: Dict[str, int] = {}
        doc_count = 0
        for doc in corpus:
            doc_count += 1
            for feature in self._extract_features(doc):
                doc_freq[feature] = doc_freq.get(feature, 0) + 1
        self._idf = {
            feat: math.log((doc_count + 1.0) / (df + 1.0)) + 1.0
            for feat, df in doc_freq.items()
        }
        return self

    def embed(self, text: str) -> List[float]:
        """Project ``text`` into a fixed-length dense float vector."""
        vec = [0.0] * self.dimension
        counts = self._extract_features(text)
        if not counts:
            return vec

        for feature, raw_tf in counts.items():
            tf = (1.0 + math.log(raw_tf)) if self.config.sublinear_tf else float(raw_tf)
            idf = self._idf.get(feature, 1.0)
            kind_weight = self.config.char_weight if feature.startswith("c:") else 1.0
            bucket, sign = _signed_hash(feature, self.dimension)
            vec[bucket] += sign * tf * idf * kind_weight

        if self.config.normalize:
            vec = l2_normalize(vec)
        return vec

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a sequence of texts using the same deterministic hash projection."""
        return [self.embed(text) for text in texts]
