"""Pure-stdlib Okapi BM25 inverted index and resume-to-JD lexical matcher."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from hirelens.matching.base import MatchResult, ScoreComponent
from hirelens.parsing.base import JobDescription, ResumeDocument

_TOKEN_RE = re.compile(r"(?:\.net|c\+\+|c#|[a-z0-9][a-z0-9_.\-/+]*)", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were",
        "will", "with", "we", "you", "your", "our", "their", "they", "who", "what",
    }
)


def tokenize_text(text: str, *, remove_stopwords: bool = True) -> List[str]:
    """Tokenize technical prose while preserving terms such as ``c++``, ``c#``, and ``.net``."""
    tokens: List[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        tok = match.group(0).strip(".,-/:")
        if not tok:
            continue
        if len(tok) == 1 and tok not in {"c", "r"}:
            continue
        if remove_stopwords and tok in _STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


@dataclass(frozen=True)
class BM25SearchResult:
    """Ranked BM25 retrieval result with matched term contributions."""

    doc_id: str
    score: float
    term_contributions: Dict[str, float] = field(default_factory=dict)


class BM25Index:
    """In-memory Okapi BM25 index supporting dynamic updates and explanations."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be > 0")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0.0, 1.0]")
        self.k1 = k1
        self.b = b
        self._doc_freqs: Dict[str, int] = {}
        self._doc_tfs: Dict[str, Counter[str]] = {}
        self._doc_lengths: Dict[str, int] = {}
        self._avgdl: float = 0.0

    def __len__(self) -> int:
        return len(self._doc_tfs)

    def _recompute_avgdl(self) -> None:
        if not self._doc_lengths:
            self._avgdl = 0.0
        else:
            self._avgdl = sum(self._doc_lengths.values()) / len(self._doc_lengths)

    def add(self, doc_id: str, text: str) -> None:
        """Index or replace a document under ``doc_id``."""
        if doc_id in self._doc_tfs:
            self.remove(doc_id)
        tokens = tokenize_text(text)
        tf = Counter(tokens)
        self._doc_tfs[doc_id] = tf
        self._doc_lengths[doc_id] = len(tokens)
        for term in tf:
            self._doc_freqs[term] = self._doc_freqs.get(term, 0) + 1
        self._recompute_avgdl()

    def build(self, documents: Sequence[Tuple[str, str]]) -> None:
        """Replace index contents with ``(doc_id, text)`` pairs."""
        self._doc_freqs.clear()
        self._doc_tfs.clear()
        self._doc_lengths.clear()
        for doc_id, text in documents:
            tokens = tokenize_text(text)
            tf = Counter(tokens)
            self._doc_tfs[doc_id] = tf
            self._doc_lengths[doc_id] = len(tokens)
            for term in tf:
                self._doc_freqs[term] = self._doc_freqs.get(term, 0) + 1
        self._recompute_avgdl()

    def remove(self, doc_id: str) -> bool:
        """Delete a document from the index."""
        tf = self._doc_tfs.pop(doc_id, None)
        if tf is None:
            return False
        self._doc_lengths.pop(doc_id, None)
        for term in tf:
            count = self._doc_freqs.get(term, 0) - 1
            if count <= 0:
                self._doc_freqs.pop(term, None)
            else:
                self._doc_freqs[term] = count
        self._recompute_avgdl()
        return True

    def idf(self, term: str) -> float:
        """Compute BM25 inverse document frequency for ``term``."""
        n_docs = len(self._doc_tfs)
        df = self._doc_freqs.get(term, 0)
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def score_document(self, query_tokens: Sequence[str], doc_id: str) -> BM25SearchResult:
        """Calculate BM25 score and per-term contribution for a single indexed document."""
        tf_map = self._doc_tfs.get(doc_id)
        if not tf_map or not query_tokens or self._avgdl <= 0:
            return BM25SearchResult(doc_id=doc_id, score=0.0)
        dl = self._doc_lengths[doc_id]
        length_norm = 1.0 - self.b + self.b * (dl / self._avgdl)
        total = 0.0
        contributions: Dict[str, float] = {}
        for term in dict.fromkeys(query_tokens):
            freq = tf_map.get(term, 0)
            if freq <= 0:
                continue
            denom = freq + self.k1 * length_norm
            contrib = self.idf(term) * ((freq * (self.k1 + 1.0)) / denom)
            contributions[term] = round(contrib, 4)
            total += contrib
        return BM25SearchResult(doc_id=doc_id, score=round(total, 4), term_contributions=contributions)

    def search(self, query: str, *, top_k: int = 10) -> List[BM25SearchResult]:
        """Rank all indexed documents against ``query`` and return top ``top_k`` hits."""
        query_tokens = tokenize_text(query)
        results = [self.score_document(query_tokens, doc_id) for doc_id in self._doc_tfs]
        results.sort(key=lambda r: (-r.score, r.doc_id))
        return results[: max(0, top_k)]


class BM25Matcher:
    """Pairwise ``CandidateMatcher`` scoring a resume against a JD with BM25."""

    name = "bm25"

    def __init__(self, index: Optional[BM25Index] = None, *, saturation: float = 8.0) -> None:
        self._index = index
        self._saturation = max(0.1, saturation)

    def score(self, resume: ResumeDocument, job: JobDescription) -> MatchResult:
        """Return a normalized ``[0, 1]`` BM25 relevance score with top matching terms."""
        if self._index is not None and resume.candidate_id in self._index._doc_tfs:
            result = self._index.score_document(tokenize_text(job.raw_text), resume.candidate_id)
        else:
            temp = BM25Index()
            temp.build([(resume.candidate_id, resume.raw_text), ("__jd__", job.raw_text)])
            result = temp.score_document(tokenize_text(job.raw_text), resume.candidate_id)

        normalized = result.score / (result.score + self._saturation) if result.score > 0 else 0.0
        top_terms = [
            term for term, _ in sorted(result.term_contributions.items(), key=lambda kv: -kv[1])[:8]
        ]
        component = ScoreComponent(
            name="bm25_lexical",
            score=round(normalized, 4),
            weight=1.0,
            explanation=f"BM25 raw score {result.score:.2f} over {len(result.term_contributions)} matched terms.",
            evidence=top_terms,
        )
        return MatchResult(
            candidate_id=resume.candidate_id,
            job_id=job.job_id,
            overall_score=round(normalized, 4),
            matcher_name=self.name,
            components=[component],
            metadata={"raw_bm25": result.score, "top_terms": top_terms},
        )
