"""Live staged and end-to-end tests for the temporary improvement graph."""

from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

from narrative_graph_improver import (
    DEFAULT_VALIDATION_RULES_PATH,
    NarrativeGraphRepository,
    ValidationReport,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
def _without_graph_namespace(snapshot: dict) -> dict:
    normalized = json.loads(json.dumps(snapshot, ensure_ascii=False))
    for node in normalized["nodes"]:
        node["properties"].pop("graph_id", None)
    for relationship in normalized["relationships"]:
        relationship["properties"].pop("graph_id", None)
    return normalized


def _load_live_proposal(graph_id: str) -> dict:
    default_proposal_path = (
        PROJECT_ROOT
        / "test_outputs"
        / f"{graph_id}_codex_l1_integration_output.json"
    )
    proposal_path = Path(
        os.getenv("NEO4J_LLM_PROPOSAL_PATH", str(default_proposal_path))
    )
    document = json.loads(proposal_path.read_text(encoding="utf-8"))
    proposal = document.get("proposal", document)
    if not isinstance(proposal, dict):
        raise ValueError(f"No proposal object in {proposal_path}")
    if proposal.get("graph_id") != graph_id:
        raise ValueError(
            f"Proposal graph_id in {proposal_path} does not match {graph_id!r}"
        )
    return proposal


def _created_relationship_id(operation: dict) -> str:
    properties = operation.get("properties")
    if isinstance(properties, dict):
        return properties["id"]
    relationship = operation.get("relationship", {})
    nested = relationship.get("properties")
    if isinstance(nested, dict):
        return nested["id"]
    return relationship["id"]


def _created_node_id(operation: dict) -> str:
    properties = operation.get("properties")
    if isinstance(properties, dict):
        return properties["id"]
    node = operation.get("node", {})
    return node.get("properties", node)["id"]


def _validation_failure_message(report: ValidationReport) -> str:
    violations = [
        f"{result.rule_id}={result.violation_count}"
        for result in report.results
        if not result.passed
    ]
    return "Cypher rule violations: " + ", ".join(violations)


@unittest.skipUnless(
    os.getenv("RUN_NEO4J_MUTATION_INTEGRATION") == "1",
    "Set RUN_NEO4J_MUTATION_INTEGRATION=1 for live Neo4j mutation tests.",
)
class TestTemporaryGraphImprovementCycle(unittest.TestCase):
    """Six real Neo4j tests; numbered tests form the staged workflow."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.repository = NarrativeGraphRepository.from_config()
        cls.graph_id = cls.repository.graph_id
        cls.temporary_graph_id = cls.repository.temporary_graph_id

    @classmethod
    def tearDownClass(cls) -> None:
        cls.repository.close()

    def _assert_graph_obeys_cypher_rules(
        self,
        graph_id: str,
    ) -> ValidationReport:
        """Run the identical validation contract for any graph_id."""

        rules_document = json.loads(
            DEFAULT_VALIDATION_RULES_PATH.read_text(encoding="utf-8")
        )
        expected_rule_ids = [item["id"] for item in rules_document["rules"]]
        report = self.repository.validate_graph(graph_id)

        self.assertEqual(report.graph_id, graph_id)
        self.assertEqual(report.rule_count, 25)
        self.assertEqual(
            [item.rule_id for item in report.results],
            expected_rule_ids,
        )
        self.assertTrue(report.passed, _validation_failure_message(report))
        return report

    def test_00_live_validate_original_graph_with_cypher_rules(self) -> None:
        self._assert_graph_obeys_cypher_rules(self.graph_id)

    def test_01_live_temporary_graph_copy(self) -> None:
        source = self.repository.get_graph_snapshot(self.graph_id)
        copy_result = self.repository.create_temporary_graph()
        temporary = self.repository.get_graph_snapshot(self.temporary_graph_id)

        self.assertEqual(
            copy_result.temporary_graph_id,
            self.temporary_graph_id,
        )
        self.assertEqual(copy_result.node_count, len(source["nodes"]))
        self.assertEqual(
            copy_result.relationship_count,
            len(source["relationships"]),
        )
        self.assertGreater(copy_result.node_count, 0)
        self.assertEqual(
            _without_graph_namespace(temporary),
            _without_graph_namespace(source),
        )
        self.assertTrue(
            all(
                item["properties"]["graph_id"] == self.temporary_graph_id
                for item in temporary["nodes"] + temporary["relationships"]
            )
        )

    def test_02_live_apply_local_llm_proposal_to_temporary_graph(self) -> None:
        proposal = _load_live_proposal(self.graph_id)
        source_before = self.repository.get_graph_snapshot(self.graph_id)
        self.assertTrue(
            self.repository.get_graph_snapshot(self.temporary_graph_id)["nodes"],
            "Run test_01_live_temporary_graph_copy first",
        )

        applied = self.repository.apply_proposal(proposal)
        temporary = self.repository.get_graph_snapshot(self.temporary_graph_id)
        temporary_nodes = {item["id"]: item for item in temporary["nodes"]}
        temporary_relationships = {
            item["id"]: item for item in temporary["relationships"]
        }

        self.assertEqual(len(applied), len(proposal["operations"]))
        self.assertTrue(applied)
        self.assertTrue(all(item.affected_count == 1 for item in applied))
        for operation in proposal["operations"]:
            operation_name = operation["operation"]
            if operation_name == "create_node":
                self.assertIn(_created_node_id(operation), temporary_nodes)
            elif operation_name == "delete_node":
                self.assertNotIn(operation["node_id"], temporary_nodes)
            elif operation_name == "create_relationship":
                self.assertIn(
                    _created_relationship_id(operation),
                    temporary_relationships,
                )
            elif operation_name == "delete_relationship":
                self.assertNotIn(
                    operation["relationship_id"],
                    temporary_relationships,
                )
            elif operation_name == "set_node_property":
                self.assertEqual(
                    temporary_nodes[operation["node_id"]]["properties"][
                        operation["property"]
                    ],
                    operation["value"],
                )
            elif operation_name == "set_relationship_property":
                self.assertEqual(
                    temporary_relationships[operation["relationship_id"]][
                        "properties"
                    ][operation["property"]],
                    operation["value"],
                )
        self.assertEqual(
            self.repository.get_graph_snapshot(self.graph_id),
            source_before,
        )

    def test_03_live_validate_temporary_graph_with_cypher_rules(self) -> None:
        self.assertTrue(
            self.repository.get_graph_snapshot(self.temporary_graph_id)["nodes"],
            "Run tests 01 and 02 first",
        )

        self._assert_graph_obeys_cypher_rules(self.temporary_graph_id)

    def test_04_live_delete_temporary_graph(self) -> None:
        self.assertTrue(
            self.repository.get_graph_snapshot(self.temporary_graph_id)["nodes"],
            "Run test_01_live_temporary_graph_copy first",
        )

        deleted = self.repository.delete_temporary_graph()

        self.assertGreater(deleted.node_count, 0)
        self.assertEqual(
            self.repository.get_graph_snapshot(self.temporary_graph_id),
            {"nodes": [], "relationships": []},
        )

    def test_05_live_complete_temporary_graph_cycle(self) -> None:
        proposal = _load_live_proposal(self.graph_id)
        source_before = self.repository.get_graph_snapshot(self.graph_id)
        try:
            copied = self.repository.create_temporary_graph()
            applied = self.repository.apply_proposal(proposal)

            self.assertGreater(copied.node_count, 0)
            self.assertEqual(len(applied), len(proposal["operations"]))
            self._assert_graph_obeys_cypher_rules(self.temporary_graph_id)
        finally:
            self.repository.delete_temporary_graph()

        self.assertEqual(
            self.repository.get_graph_snapshot(self.temporary_graph_id),
            {"nodes": [], "relationships": []},
        )
        self.assertEqual(
            self.repository.get_graph_snapshot(self.graph_id),
            source_before,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
