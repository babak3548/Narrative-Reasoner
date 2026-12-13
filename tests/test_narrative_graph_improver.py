"""Real integration tests for one-Letter OpenAI proposals."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest

from openai_client import openai_session

from narrative_graph_improver import (
    PROJECT_ROOT,
    DEFAULT_SCHEMA_PATH,
    NarrativeGraphRepository,
    SEMANTIC_DIMENSIONS,
    build_improvement_prompt,
    compact_schema_contract,
    extract_schema_contract,
    run_node_improvement,
    schema_contract_as_text,
    write_node_improvement_result,
)


def print_utf8(text: str) -> None:
    """Print Unicode-rich graph data reliably on Windows test consoles."""

    binary_stream = getattr(sys.stdout, "buffer", None)
    if binary_stream is None:
        print(text)
        return
    binary_stream.write((text + "\n").encode("utf-8"))
    binary_stream.flush()


class TestSchemaContract(unittest.TestCase):
    def test_contract_is_extracted_from_project_schema(self) -> None:
        contract = extract_schema_contract(DEFAULT_SCHEMA_PATH)

        self.assertIn("Letter", contract["allowed_node_types"])
        self.assertIn(
            "RESPONDS_TO", contract["allowed_relationship_types"]
        )

        letter_contract = next(
            item
            for item in contract["node_contracts"]
            if "Letter" in item["labels"]
        )
        self.assertTrue(letter_contract["properties"]["graph_id"]["mandatory"])
        self.assertTrue(letter_contract["properties"]["id"]["mandatory"])

    def test_prompt_contract_is_compact_and_keeps_schema_rules(self) -> None:
        full_contract = extract_schema_contract(DEFAULT_SCHEMA_PATH)
        compact_contract = compact_schema_contract(full_contract)
        compact_text = schema_contract_as_text(DEFAULT_SCHEMA_PATH)

        self.assertEqual(json.loads(compact_text), compact_contract)
        self.assertEqual(
            compact_contract["allowed_node_types"],
            full_contract["allowed_node_types"],
        )
        self.assertEqual(
            compact_contract["allowed_relationship_types"],
            full_contract["allowed_relationship_types"],
        )
        self.assertEqual(
            compact_contract["common_narrative_node_properties"]["graph_id"],
            "!str",
        )
        self.assertEqual(
            compact_contract["node_contracts"]["Letter+NarrativeNode"]["act"],
            "!int",
        )
        self.assertEqual(
            compact_contract["node_contracts"]["Letter+NarrativeNode"][
                "opening_quote"
            ],
            "?str",
        )
        self.assertEqual(
            compact_contract["common_relationship_properties"]["id"],
            "!str",
        )

        common_node_names = set(
            compact_contract["common_narrative_node_properties"]
        )
        for node_contract in full_contract["node_contracts"]:
            compact_name = "+".join(node_contract["labels"])
            compact_names = set(
                compact_contract["node_contracts"][compact_name]
            )
            if "NarrativeNode" in node_contract["labels"]:
                compact_names.update(common_node_names)
            self.assertEqual(
                compact_names,
                set(node_contract["properties"]),
                msg=f"Property mismatch for {compact_name}",
            )

        common_relationship_names = set(
            compact_contract["common_relationship_properties"]
        )
        for relationship_contract in full_contract[
            "relationship_contracts"
        ]:
            relationship_type = relationship_contract["type"]
            compact_names = set(
                compact_contract["relationship_contracts"][
                    relationship_type
                ]
            )
            compact_names.update(common_relationship_names)
            self.assertEqual(
                compact_names,
                set(relationship_contract["properties"]),
                msg=f"Property mismatch for {relationship_type}",
            )

        self.assertLess(
            len(compact_text),
            len(json.dumps(full_contract, ensure_ascii=False, indent=2)) // 2,
        )

    def test_improvement_prompt_does_not_include_cypher_queries(self) -> None:
        prompt = build_improvement_prompt(
            schema_contract=schema_contract_as_text(DEFAULT_SCHEMA_PATH),
            global_overview={"graph_id": "test_graph", "letters": []},
            round_number=1,
            target_node_id="L1",
            local_context={"focus_node": {"id": "L1"}},
        )

        self.assertNotIn('"cypher_query"', prompt)
        self.assertNotIn("MATCH (reply:Letter)", prompt)
        self.assertNotIn("LITERARY GOAL FOR THIS STEP", prompt)
        self.assertIn("FIXED SEMANTIC DIMENSIONS", prompt)
        self.assertIn("prose-realization plan", prompt)
        self.assertIn("vocabulary, tone, sentence pattern", prompt)
        self.assertIn("visual or auditory motifs", prompt)
        for dimension_id in SEMANTIC_DIMENSIONS:
            self.assertIn(dimension_id, prompt)


@unittest.skipUnless(
    os.getenv("RUN_OPENAI_L1_INTEGRATION") == "1",
    "Set RUN_OPENAI_L1_INTEGRATION=1 to call Neo4j and OpenAI API.",
)
class TestLiveOpenAIL1Integration(unittest.TestCase):
    def test_live_l1_prompt_and_openai_proposal(self) -> None:
        """Fetch real L1 data, print the prompt, and print OpenAI JSON output."""

        schema_contract = schema_contract_as_text()

        with NarrativeGraphRepository.from_config() as repository:
            with openai_session() as thread:
                result = run_node_improvement(
                    repository=repository,
                    thread=thread,
                    schema_contract=schema_contract,
                    target_node_id="L1",
                    round_number=1,
                )

        output_path = Path(
            os.getenv(
                "OPENAI_L1_OUTPUT_PATH",
                str(
                    PROJECT_ROOT
                    / "outputs"
                    / f"{result.graph_id}_openai_l1_integration_output.json"
                ),
            )
        )
        written_path = write_node_improvement_result(result, output_path)

        print_utf8("\n--- LIVE L1 PROMPT ---\n")
        print_utf8(result.prompt)
        print_utf8("\n--- LIVE OPENAI L1 PROPOSAL ---\n")
        print_utf8(
            json.dumps(
                result.proposal,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        print_utf8(f"\nSaved complete test output to: {written_path.resolve()}")

        self.assertEqual(result.proposal.get("target_node_id"), "L1")
        self.assertIsInstance(result.proposal.get("operations"), list)
        self.assertTrue(written_path.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
