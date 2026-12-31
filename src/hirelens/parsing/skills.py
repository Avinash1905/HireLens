"""Hierarchical skill taxonomy, alias normalizer, and resume skill extractor."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, Iterable, List, Optional, Set, Tuple

from hirelens.parsing.base import SkillItem


@dataclass(frozen=True)
class SkillNode:
    """Single canonical skill entry inside a category hierarchy."""

    canonical: str
    category: str
    parent: Optional[str] = None
    aliases: Tuple[str, ...] = ()


_DEFAULT_TAXONOMY: Tuple[SkillNode, ...] = (
    # Languages
    SkillNode("python", "language", aliases=("py", "python3", "python 3")),
    SkillNode("javascript", "language", aliases=("js", "ecmascript", "es6")),
    SkillNode("typescript", "language", parent="javascript", aliases=("ts",)),
    SkillNode("java", "language", aliases=("jvm", "java 17", "java 21")),
    SkillNode("go", "language", aliases=("golang",)),
    SkillNode("rust", "language", aliases=("rustlang",)),
    SkillNode("c++", "language", aliases=("cpp", "c/c++")),
    SkillNode("c#", "language", aliases=("csharp", "c-sharp")),
    SkillNode("sql", "language", aliases=("t-sql", "pl/sql")),
    SkillNode("bash", "language", aliases=("shell", "shell scripting", "sh")),
    # Web & API frameworks
    SkillNode("fastapi", "framework", parent="python", aliases=("fast api",)),
    SkillNode("django", "framework", parent="python", aliases=("drf", "django rest framework")),
    SkillNode("flask", "framework", parent="python"),
    SkillNode("react", "framework", parent="javascript", aliases=("reactjs", "react.js")),
    SkillNode("nextjs", "framework", parent="react", aliases=("next.js", "next")),
    SkillNode("vue", "framework", parent="javascript", aliases=("vuejs", "vue.js")),
    SkillNode("nodejs", "framework", parent="javascript", aliases=("node.js", "node")),
    SkillNode("spring boot", "framework", parent="java", aliases=("spring", "springboot")),
    SkillNode(".net", "framework", parent="c#", aliases=("dotnet", "asp.net", "asp.net core")),
    SkillNode("graphql", "api", aliases=("gql",)),
    SkillNode("rest", "api", aliases=("restful", "rest api", "rest apis")),
    SkillNode("grpc", "api", aliases=("protobuf", "protocol buffers")),
    # Data & Databases
    SkillNode("postgresql", "database", parent="sql", aliases=("postgres", "psql")),
    SkillNode("mysql", "database", parent="sql", aliases=("mariadb",)),
    SkillNode("sqlite", "database", parent="sql"),
    SkillNode("mongodb", "database", aliases=("mongo", "nosql")),
    SkillNode("redis", "database", aliases=("elasticache",)),
    SkillNode("elasticsearch", "database", aliases=("opensearch", "elastic")),
    SkillNode("snowflake", "data", aliases=("snowflake db",)),
    SkillNode("spark", "data", aliases=("pyspark", "apache spark")),
    SkillNode("kafka", "data", aliases=("apache kafka", "kafka streams")),
    SkillNode("airflow", "data", aliases=("apache airflow",)),
    SkillNode("dbt", "data", aliases=("data build tool",)),
    # ML & AI
    SkillNode("pytorch", "ml", parent="python", aliases=("torch",)),
    SkillNode("tensorflow", "ml", parent="python", aliases=("tf", "keras")),
    SkillNode("scikit-learn", "ml", parent="python", aliases=("sklearn",)),
    SkillNode("pandas", "ml", parent="python"),
    SkillNode("numpy", "ml", parent="python"),
    SkillNode("nlp", "ml", aliases=("natural language processing", "spacy", "transformers")),
    SkillNode("llm", "ml", aliases=("large language models", "rag", "langchain")),
    # Cloud & DevOps
    SkillNode("aws", "cloud", aliases=("amazon web services", "ec2", "s3", "lambda")),
    SkillNode("gcp", "cloud", aliases=("google cloud", "google cloud platform", "bigquery")),
    SkillNode("azure", "cloud", aliases=("microsoft azure",)),
    SkillNode("docker", "devops", aliases=("containers", "containerization")),
    SkillNode("kubernetes", "devops", parent="docker", aliases=("k8s", "eks", "gke", "aks")),
    SkillNode("terraform", "devops", aliases=("iac", "infrastructure as code")),
    SkillNode("ci/cd", "devops", aliases=("github actions", "gitlab ci", "jenkins", "circleci")),
    SkillNode("linux", "devops", aliases=("ubuntu", "unix")),
    SkillNode("prometheus", "observability", aliases=("grafana", "opentelemetry", "datadog")),
    # Practices
    SkillNode("microservices", "architecture", aliases=("distributed systems", "event-driven")),
    SkillNode("testing", "quality", aliases=("pytest", "junit", "unit testing", "tdd")),
    SkillNode("git", "tooling", aliases=("github", "gitlab")),
    SkillNode("agile", "methodology", aliases=("scrum", "kanban")),
)


def _compile_term(term: str) -> re.Pattern[str]:
    escaped = re.escape(term)
    return re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", re.IGNORECASE)


_YEARS_NEAR_RE = re.compile(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)", re.IGNORECASE)


class SkillTaxonomy:
    """In-memory hierarchical taxonomy mapping aliases to canonical skill nodes."""

    def __init__(self, nodes: Optional[Iterable[SkillNode]] = None) -> None:
        self._nodes: Dict[str, SkillNode] = {}
        self._aliases: Dict[str, str] = {}
        self._children: Dict[str, Set[str]] = {}
        for node in nodes if nodes is not None else _DEFAULT_TAXONOMY:
            self.add(node)

    def add(self, node: SkillNode) -> None:
        """Register a skill node and all of its lowercase aliases."""
        key = node.canonical.strip().lower()
        normalized = SkillNode(
            canonical=key,
            category=node.category.strip().lower(),
            parent=node.parent.strip().lower() if node.parent else None,
            aliases=tuple(a.strip().lower() for a in node.aliases),
        )
        self._nodes[key] = normalized
        self._aliases[key] = key
        for alias in normalized.aliases:
            self._aliases[alias] = key
        if normalized.parent:
            self._children.setdefault(normalized.parent, set()).add(key)

    def normalize(self, raw_skill: str) -> str:
        """Map an alias or mixed-case skill name to its canonical identifier."""
        cleaned = raw_skill.strip().lower()
        return self._aliases.get(cleaned, cleaned)

    def get(self, raw_skill: str) -> Optional[SkillNode]:
        """Return the ``SkillNode`` for ``raw_skill`` if known."""
        return self._nodes.get(self.normalize(raw_skill))

    def ancestors(self, raw_skill: str) -> List[str]:
        """Return parent skill chain ordered nearest-first."""
        chain: List[str] = []
        current = self.get(raw_skill)
        visited: Set[str] = set()
        while current and current.parent and current.parent not in visited:
            visited.add(current.parent)
            chain.append(current.parent)
            current = self._nodes.get(current.parent)
        return chain

    def expand(self, skills: Iterable[str], *, include_ancestors: bool = True) -> Set[str]:
        """Expand a skill set with normalized names and optional parent skills."""
        expanded: Set[str] = set()
        for skill in skills:
            canon = self.normalize(skill)
            expanded.add(canon)
            if include_ancestors:
                expanded.update(self.ancestors(canon))
        return expanded

    def all_patterns(self) -> List[Tuple[str, str, re.Pattern[str]]]:
        """Compile longest-first match patterns as ``(canonical, alias, regex)``."""
        pairs: List[Tuple[str, str]] = list((canon, alias) for alias, canon in self._aliases.items())
        pairs.sort(key=lambda item: len(item[1]), reverse=True)
        return [(canon, alias, _compile_term(alias)) for canon, alias in pairs]


class SkillExtractor:
    """Detect and normalize skills inside resume or job-description text."""

    def __init__(self, taxonomy: Optional[SkillTaxonomy] = None) -> None:
        self.taxonomy = taxonomy or SkillTaxonomy()
        self._patterns = self.taxonomy.all_patterns()

    def extract(self, text: str) -> List[SkillItem]:
        """Return detected ``SkillItem`` entries sorted by occurrence count."""
        counts: Dict[str, int] = {}
        aliases_hit: Dict[str, Set[str]] = {}
        years_hint: Dict[str, float] = {}

        for canonical, alias, pattern in self._patterns:
            matches = list(pattern.finditer(text))
            if not matches:
                continue
            counts[canonical] = counts.get(canonical, 0) + len(matches)
            aliases_hit.setdefault(canonical, set()).add(alias)
            for match in matches:
                window = text[max(0, match.start() - 28) : min(len(text), match.end() + 28)]
                yr_match = _YEARS_NEAR_RE.search(window)
                if yr_match:
                    val = float(yr_match.group(1))
                    years_hint[canonical] = max(years_hint.get(canonical, 0.0), val)

        items: List[SkillItem] = []
        for canonical, occ in counts.items():
            node = self.taxonomy.get(canonical)
            items.append(
                SkillItem(
                    canonical=canonical,
                    category=node.category if node else "general",
                    aliases_matched=sorted(aliases_hit.get(canonical, set())),
                    occurrences=occ,
                    inferred_years=years_hint.get(canonical),
                )
            )
        return sorted(items, key=lambda item: (-item.occurrences, item.canonical))
