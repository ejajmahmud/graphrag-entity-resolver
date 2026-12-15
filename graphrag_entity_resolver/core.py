"""Core deterministic + fuzzy entity resolution over GraphRAG knowledge triples."""
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


CORP_SUFFIXES: Set[str] = {
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "llc",
    "ltd",
    "limited",
    "co",
    "company",
    "gmbh",
    "plc",
}


class EntityResolverError(ValueError):
    """Raised on invalid resolver thresholds or empty/malformed triples."""


@dataclass(frozen=True)
class Triple:
    """Directed knowledge graph triple extracted from a document chunk."""

    subject: str
    predicate: str
    obj: str
    source_id: str = ""

    def __post_init__(self) -> None:
        if not self.subject.strip() or not self.predicate.strip() or not self.obj.strip():
            raise EntityResolverError("Triple subject, predicate, and obj must be non-empty.")

    def to_dict(self) -> Dict[str, str]:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "obj": self.obj,
            "source_id": self.source_id,
        }


@dataclass(frozen=True)
class EntityCluster:
    """Resolved canonical entity cluster and its merged surface aliases."""

    canonical_name: str
    aliases: Tuple[str, ...]
    mention_count: int


@dataclass(frozen=True)
class EntityResolutionResult:
    """Output containing canonical clusters, alias map, and deduplicated triples."""

    clusters: Tuple[EntityCluster, ...]
    alias_map: Dict[str, str]
    rewritten_triples: Tuple[Triple, ...]
    raw_entity_count: int
    canonical_entity_count: int
    candidate_pairs_evaluated: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "raw_entity_count": self.raw_entity_count,
            "canonical_entity_count": self.canonical_entity_count,
            "candidate_pairs_evaluated": self.candidate_pairs_evaluated,
            "alias_map": self.alias_map,
            "clusters": [
                {
                    "canonical_name": c.canonical_name,
                    "aliases": list(c.aliases),
                    "mention_count": c.mention_count,
                }
                for c in self.clusters
            ],
            "rewritten_triples": [t.to_dict() for t in self.rewritten_triples],
        }


def normalize_entity_surface(text: str) -> str:
    """Normalize punctuation, whitespace, and trailing corporate suffixes."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    tokens = [tok for tok in cleaned.split() if tok]
    while len(tokens) > 1 and tokens[-1] in CORP_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def jaro_winkler_similarity(s1: str, s2: str, prefix_scale: float = 0.1) -> float:
    """Compute Jaro-Winkler string similarity in [0.0, 1.0]."""
    if s1 == s2:
        return 1.0
    if not s1 or not s2:
        return 0.0

    len1, len2 = len(s1), len(s2)
    match_dist = max(0, (max(len1, len2) // 2) - 1)
    s1_matches = [False] * len1
    s2_matches = [False] * len2
    matches = 0

    for i in range(len1):
        start = max(0, i - match_dist)
        end = min(i + match_dist + 1, len2)
        for j in range(start, end):
            if not s2_matches[j] and s1[i] == s2[j]:
                s1_matches[i] = True
                s2_matches[j] = True
                matches += 1
                break

    if matches == 0:
        return 0.0

    transpositions = 0
    k = 0
    for i in range(len1):
        if s1_matches[i]:
            while not s2_matches[k]:
                k += 1
            if s1[i] != s2[k]:
                transpositions += 1
            k += 1

    jaro = (
        (matches / len1) + (matches / len2) + ((matches - transpositions / 2.0) / matches)
    ) / 3.0

    prefix = 0
    for c1, c2 in zip(s1[:4], s2[:4]):
        if c1 == c2:
            prefix += 1
        else:
            break
    return min(1.0, jaro + prefix * prefix_scale * (1.0 - jaro))


def token_jaccard_similarity(a: str, b: str) -> float:
    """Compute Jaccard similarity over whitespace-delimited normalized tokens."""
    ta = set(a.split())
    tb = set(b.split())
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _acronym_for(norm_text: str) -> str:
    tokens = [t for t in norm_text.split() if t]
    if len(tokens) < 2:
        return ""
    return "".join(t[0] for t in tokens)


def _composite_similarity(raw_a: str, raw_b: str, norm_a: str, norm_b: str) -> float:
    if norm_a == norm_b:
        return 1.0
    compact_a = norm_a.replace(" ", "")
    compact_b = norm_b.replace(" ", "")
    if compact_a == compact_b and compact_a:
        return 0.98
    acro_a = _acronym_for(norm_a)
    acro_b = _acronym_for(norm_b)
    if (acro_a and acro_a == compact_b) or (acro_b and acro_b == compact_a):
        return 0.92
    jw = jaro_winkler_similarity(compact_a, compact_b)
    jac = token_jaccard_similarity(norm_a, norm_b)
    return 0.65 * jw + 0.35 * jac


class _UnionFind:
    def __init__(self, items: Sequence[str]) -> None:
        self.parent: Dict[str, str] = {x: x for x in items}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _blocking_keys(norm_text: str) -> Set[str]:
    keys: Set[str] = set()
    compact = norm_text.replace(" ", "")
    if compact:
        keys.add("p2:" + compact[:2])
    tokens = norm_text.split()
    for tok in tokens:
        if len(tok) >= 3:
            keys.add("t3:" + tok[:3])
        else:
            keys.add("tok:" + tok)
    acro = _acronym_for(norm_text)
    if acro:
        keys.add("p2:" + acro[:2])
        keys.add("tok:" + acro)
    return keys


def resolve_knowledge_graph(
    triples: Sequence[Triple],
    similarity_threshold: float = 0.85,
    explicit_aliases: Optional[Iterable[Tuple[str, str]]] = None,
) -> EntityResolutionResult:
    """Resolve entity aliases across triples and rewrite triples to canonical names."""
    if not (0.0 < similarity_threshold <= 1.0):
        raise EntityResolverError("similarity_threshold must be in (0.0, 1.0].")

    mention_counts: Counter = Counter()
    for t in triples:
        mention_counts[t.subject] += 1
        mention_counts[t.obj] += 1

    entities = sorted(mention_counts.keys())
    norm_map = {e: normalize_entity_surface(e) for e in entities}

    blocks: Dict[str, List[str]] = defaultdict(list)
    for ent in entities:
        for key in _blocking_keys(norm_map[ent]):
            blocks[key].append(ent)

    candidate_pairs: Set[Tuple[str, str]] = set()
    for members in blocks.values():
        if len(members) < 2:
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                pair = (a, b) if a < b else (b, a)
                candidate_pairs.add(pair)

    uf = _UnionFind(entities)
    for a, b in sorted(candidate_pairs):
        score = _composite_similarity(a, b, norm_map[a], norm_map[b])
        if score >= similarity_threshold:
            uf.union(a, b)

    if explicit_aliases:
        entity_set = set(entities)
        for a, b in explicit_aliases:
            if a in entity_set and b in entity_set:
                uf.union(a, b)

    groups: Dict[str, List[str]] = defaultdict(list)
    for ent in entities:
        groups[uf.find(ent)].append(ent)

    alias_map: Dict[str, str] = {}
    clusters: List[EntityCluster] = []
    for members in groups.values():
        # Pick canonical surface form: highest mentions, clean non-corp suffix, longest informative form.
        canonical = max(
            members,
            key=lambda m: (mention_counts[m], -len(m) if m.lower().endswith("inc.") else 0, len(m), m),
        )
        # Prefer shorter clean form when counts tie and one has corporate punctuation removed.
        top_count = max(mention_counts[m] for m in members)
        top_members = [m for m in members if mention_counts[m] == top_count]
        canonical = min(
            top_members,
            key=lambda m: (len(m) - len(norm_map[m]), -len(norm_map[m]), m),
        )
        for m in members:
            alias_map[m] = canonical
        clusters.append(
            EntityCluster(
                canonical_name=canonical,
                aliases=tuple(sorted(members)),
                mention_count=sum(mention_counts[m] for m in members),
            )
        )

    clusters.sort(key=lambda c: (-c.mention_count, c.canonical_name))

    seen_triples: Set[Tuple[str, str, str, str]] = set()
    rewritten: List[Triple] = []
    for t in triples:
        cs = alias_map[t.subject]
        co = alias_map[t.obj]
        key = (cs, t.predicate, co, t.source_id)
        if key not in seen_triples:
            seen_triples.add(key)
            rewritten.append(Triple(subject=cs, predicate=t.predicate, obj=co, source_id=t.source_id))

    return EntityResolutionResult(
        clusters=tuple(clusters),
        alias_map=alias_map,
        rewritten_triples=tuple(rewritten),
        raw_entity_count=len(entities),
        canonical_entity_count=len(clusters),
        candidate_pairs_evaluated=len(candidate_pairs),
    )
