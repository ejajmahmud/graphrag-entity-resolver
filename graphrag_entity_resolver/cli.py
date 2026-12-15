"""CLI entrypoint for graphrag-entity-resolver."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import EntityResolverError, Triple, resolve_knowledge_graph


def _demo_triples() -> List[Triple]:
    return [
        Triple("OpenAI Inc.", "developed", "GPT-4", source_id="d1"),
        Triple("OpenAI", "operates", "ChatGPT", source_id="d2"),
        Triple("Open AI", "released", "GPT 4", source_id="d3"),
        Triple("GraphRAG", "uses", "Knowledge Graph", source_id="d4"),
        Triple("Knowledge Graph", "aliases", "KG", source_id="d5"),
        Triple("Microsoft Corp.", "invested_in", "OpenAI", source_id="d6"),
        Triple("Microsoft", "builds", "Azure AI", source_id="d7"),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="graphrag-entity-resolver",
        description="Resolve canonical entities across GraphRAG extracted triples.",
    )
    parser.add_argument("--triples-file", default=None, help="JSON file of {subject, predicate, obj, source_id}")
    parser.add_argument("--threshold", type=float, default=0.84, help="Similarity threshold in (0, 1]")
    parser.add_argument("--demo", action="store_true", help="Run built-in GraphRAG entity resolution demo")
    args = parser.parse_args(argv)

    try:
        if args.triples_file:
            raw = json.loads(Path(args.triples_file).read_text(encoding="utf-8"))
            triples = [
                Triple(
                    subject=item["subject"],
                    predicate=item["predicate"],
                    obj=item["obj"],
                    source_id=item.get("source_id", ""),
                )
                for item in raw
            ]
        else:
            triples = _demo_triples()

        result = resolve_knowledge_graph(triples, similarity_threshold=args.threshold)
        print(json.dumps({"status": "ok", "resolution": result.to_dict()}, indent=2))
        return 0
    except (EntityResolverError, OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
