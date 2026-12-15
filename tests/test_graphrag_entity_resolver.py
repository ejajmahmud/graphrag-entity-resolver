"""Unit tests for graphrag_entity_resolver."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from graphrag_entity_resolver import (
    EntityResolverError,
    Triple,
    jaro_winkler_similarity,
    normalize_entity_surface,
    resolve_knowledge_graph,
)
from graphrag_entity_resolver.cli import main


class TestGraphRagEntityResolver(unittest.TestCase):
    def test_jaro_winkler_and_normalization(self) -> None:
        self.assertEqual(normalize_entity_surface("Anthropic, Inc."), "anthropic")
        self.assertGreater(jaro_winkler_similarity("openai", "openal"), 0.85)
        self.assertEqual(jaro_winkler_similarity("", "abc"), 0.0)

    def test_resolves_corporate_spacing_and_acronyms(self) -> None:
        triples = [
            Triple("OpenAI Inc.", "created", "GPT-4", "d1"),
            Triple("Open AI", "created", "GPT 4", "d2"),
            Triple("OpenAI", "released", "Whisper", "d3"),
            Triple("Retrieval Augmented Generation", "improves", "LLM", "d4"),
            Triple("RAG", "reduces", "Hallucination", "d5"),
        ]
        res = resolve_knowledge_graph(triples, similarity_threshold=0.85)
        self.assertEqual(res.alias_map["OpenAI Inc."], res.alias_map["Open AI"])
        self.assertEqual(res.alias_map["OpenAI"], res.alias_map["OpenAI Inc."])
        self.assertEqual(res.alias_map["GPT-4"], res.alias_map["GPT 4"])
        self.assertEqual(res.alias_map["Retrieval Augmented Generation"], res.alias_map["RAG"])
        self.assertLess(res.canonical_entity_count, res.raw_entity_count)

    def test_errors_and_empty_input(self) -> None:
        empty = resolve_knowledge_graph([])
        self.assertEqual(empty.raw_entity_count, 0)
        with self.assertRaises(EntityResolverError):
            Triple("", "rel", "obj")
        with self.assertRaises(EntityResolverError):
            resolve_knowledge_graph([], similarity_threshold=1.5)

    def test_cli_demo_and_error(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["status"], "ok")
        self.assertLess(payload["resolution"]["canonical_entity_count"], payload["resolution"]["raw_entity_count"])

        err = io.StringIO()
        with redirect_stderr(err):
            bad_rc = main(["--demo", "--threshold", "0.0"])
        self.assertEqual(bad_rc, 1)


if __name__ == "__main__":
    unittest.main()
