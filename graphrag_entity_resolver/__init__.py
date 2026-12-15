"""GraphRAG Entity Resolver: blocking, Jaro-Winkler/Jaccard matching & connected components."""
from .core import (
    EntityCluster,
    EntityResolutionResult,
    EntityResolverError,
    Triple,
    jaro_winkler_similarity,
    normalize_entity_surface,
    resolve_knowledge_graph,
    token_jaccard_similarity,
)

__version__ = "0.1.0"
__all__ = [
    "EntityCluster",
    "EntityResolutionResult",
    "EntityResolverError",
    "Triple",
    "jaro_winkler_similarity",
    "normalize_entity_surface",
    "resolve_knowledge_graph",
    "token_jaccard_similarity",
]
