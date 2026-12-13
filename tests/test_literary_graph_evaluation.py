"""Local acceptance-boundary tests and an opt-in live literary evaluation."""

from copy import deepcopy
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from literary_graph_evaluation import (
    _comparison_contexts,
    evaluate_literary_change,
    run_evaluated_improvement_step,
    run_improvement_loop,
)
from narrative_graph_improver import (
    TARGET_NODE_TYPES,
    GraphPromotionResult,
    NodeImprovementResult,
    NarrativeGraphRepository,
    Neo4jConfig,
    ProposalValidationError,
    SEMANTIC_DIMENSIONS,
    ValidationReport,
    ValidationRuleResult,
)


def snapshot(description: str, graph_id: str = "story") -> dict:
    return {
        "nodes": [{"id": "L1", "labels": ["Letter", "NarrativeNode"],
                   "properties": {"id": "L1", "graph_id": graph_id,
                                  "description": description}}],
        "relationships": [],
    }


def score_payload(
    changes: dict[str, tuple[int, int]] | None = None,
) -> dict:
    changes = changes or {}
    dimensions = {}
    for dimension_id in SEMANTIC_DIMENSIONS:
        before_score, after_score = changes.get(dimension_id, (3, 3))
        dimensions[dimension_id] = {
            "before_score": before_score,
            "after_score": after_score,
            "before_evidence": f"BEFORE evidence for {dimension_id}",
            "after_evidence": f"AFTER evidence for {dimension_id}",
            "reason": f"Score reason for {dimension_id}",
        }
    return {"dimensions": dimensions, "reason": "Overall comparison."}


class TestLiteraryEvaluation(unittest.TestCase):
    def test_judge_validates_response_and_preserves_errors(self) -> None:
        valid = score_payload({"motivational_depth": (2, 4)})
        invalid_score = score_payload()
        invalid_score["dimensions"]["motivational_depth"]["after_score"] = 6
        missing_dimension = score_payload()
        missing_dimension["dimensions"].pop("thematic_resonance")
        empty_evidence = score_payload()
        empty_evidence["dimensions"]["relational_subtext"]["after_evidence"] = ""
        for raw in (
            json.dumps(valid),
            "not json",
            json.dumps(invalid_score),
            json.dumps(missing_dimension),
            json.dumps(empty_evidence),
            json.dumps({**valid, "verdict": "improved"}),
        ):
            with self.subTest(raw=raw), patch(
                "literary_graph_evaluation.openai_session"
            ) as factory:
                factory.return_value.__enter__.return_value.run.return_value = (
                    SimpleNamespace(final_response=raw)
                )
                result = evaluate_literary_change(
                    global_overview={}, before_context=snapshot("before"),
                    after_context=snapshot("after"),
                )
                self.assertEqual(result["raw_response"], raw)
                self.assertEqual(result["status"],
                                 "evaluated" if raw == json.dumps(valid) else "evaluation_error")
                if raw == json.dumps(valid):
                    self.assertEqual(result["judgment"]["verdict"], "improved")
                    self.assertEqual(
                        result["judgment"]["improved_dimensions"],
                        ["motivational_depth"],
                    )
                    self.assertFalse(result["judgment"]["regression"])
                judge_prompt = factory.return_value.__enter__.return_value.run.call_args.args[0]
                self.assertIn("FIXED SEMANTIC DIMENSIONS", judge_prompt)
                self.assertIn("1 = serious weakness", judge_prompt)
                self.assertIn("prose-realization plan", judge_prompt)
                self.assertIn("final wording or prose", judge_prompt)
                for dimension_id in SEMANTIC_DIMENSIONS:
                    self.assertIn(dimension_id, judge_prompt)
                factory.assert_called_once_with(log_fields=None, model_key="judge_model")

    def test_sdk_failure_is_not_unchanged(self) -> None:
        with patch("literary_graph_evaluation.openai_session") as factory:
            factory.return_value.__enter__.side_effect = RuntimeError("SDK unavailable")
            result = evaluate_literary_change(
                global_overview={}, before_context={}, after_context={},
            )
        self.assertEqual(result["status"], "evaluation_error")
        self.assertIsNone(result["judgment"])
        self.assertIn("SDK unavailable", result["error"])

    def test_code_derives_verdict_from_all_five_scores(self) -> None:
        cases = (
            ({}, "unchanged", [], []),
            (
                {"motivational_depth": (2, 3)},
                "improved",
                ["motivational_depth"],
                [],
            ),
            (
                {
                    "motivational_depth": (2, 4),
                    "relational_subtext": (4, 3),
                },
                "worse",
                ["motivational_depth"],
                ["relational_subtext"],
            ),
        )
        for changes, verdict, improved, regressed in cases:
            raw = json.dumps(score_payload(changes))
            with self.subTest(verdict=verdict), patch(
                "literary_graph_evaluation.openai_session"
            ) as factory:
                factory.return_value.__enter__.return_value.run.return_value = (
                    SimpleNamespace(final_response=raw)
                )
                result = evaluate_literary_change(
                    global_overview={}, before_context=snapshot("before"),
                    after_context=snapshot("after"),
                )
            self.assertEqual(result["status"], "evaluated")
            self.assertEqual(result["judgment"]["verdict"], verdict)
            self.assertEqual(result["judgment"]["improved_dimensions"], improved)
            self.assertEqual(result["judgment"]["regressed_dimensions"], regressed)

    def test_context_includes_removed_and_remote_changed_entities(self) -> None:
        before = snapshot("unchanged")
        before["nodes"].append({"id": "REMOTE", "properties": {"description": "old"}})
        after = deepcopy(before)
        after["nodes"][1]["properties"]["description"] = "new"
        old, new = _comparison_contexts(before, after, "L1")
        self.assertIn(after["nodes"][1], new["nodes"])
        after["nodes"].pop()
        old, new = _comparison_contexts(before, after, "L1")
        self.assertIn(before["nodes"][1], old["nodes"])
        self.assertNotIn(before["nodes"][1], new["nodes"])

    def test_step_acceptance_and_cleanup(self) -> None:
        for case in ("accepted", "unchanged", "worse", "regression", "evaluation_error",
                     "rejected_structure", "proposal_contract", "no_change", "no_proposal"):
            with self.subTest(case=case), TemporaryDirectory() as folder, patch(
                "literary_graph_evaluation.openai_session"
            ), patch("literary_graph_evaluation.run_node_improvement") as propose, patch(
                "literary_graph_evaluation.evaluate_literary_change"
            ) as judge:
                repository = MagicMock()
                repository.graph_id = "story"
                repository.temporary_graph_id = "story_temp"
                before = snapshot("before")
                after = snapshot("before" if case == "no_change" else "after", "story_temp")
                repository.get_graph_snapshot.side_effect = [
                    {"nodes": [], "relationships": []}, before, before, after,
                ]
                repository.get_global_overview.return_value = {"letters": []}
                repository.validate_graph.return_value = ValidationReport(
                    graph_id="story_temp",
                    results=(ValidationRuleResult(
                        rule_id="HR-01", rule_type="error", title="Authorship",
                        violations=({"entity_id": "L1"},) if case == "rejected_structure" else (),
                    ),),
                )
                if case == "proposal_contract":
                    repository.apply_proposal.side_effect = ProposalValidationError(
                        "Unsupported node property: invented_field"
                    )
                proposal = {"graph_id": "story", "operations": [] if case == "no_proposal"
                            else [{"operation": "set_node_property", "node_id": "L1",
                                   "property": "description", "value": "after", "reason": "motive"}]}
                propose.return_value = NodeImprovementResult(
                    graph_id="story", target_node_id="L1", round_number=1,
                    prompt="proposal prompt", raw_response=json.dumps(proposal), proposal=proposal,
                )
                improved = ["motivational_depth"] if case in (
                    "accepted", "regression"
                ) else []
                regressed = ["relational_subtext"] if case in (
                    "worse", "regression"
                ) else []
                judge.return_value = {
                    "status": "evaluation_error" if case == "evaluation_error" else "evaluated",
                    "judgment": {
                        "improved_dimensions": improved,
                        "regressed_dimensions": regressed,
                    },
                }
                output_path = Path(folder) / "report.txt"
                result = run_evaluated_improvement_step(
                    repository=repository, target_node_id="L1", output_path=output_path,
                )
                expected = (
                    "rejected_literary"
                    if case in ("unchanged", "worse", "regression")
                    else "rejected_structure"
                    if case == "proposal_contract"
                    else case
                )
                self.assertEqual(result["status"], expected)
                self.assertEqual(json.loads(output_path.read_text(encoding="utf-8"))["status"], expected)
                if case in ("accepted", "no_proposal"):
                    repository.delete_temporary_graph.assert_not_called()
                else:
                    repository.delete_temporary_graph.assert_called_once_with()
                if case in (
                    "no_change", "no_proposal", "rejected_structure",
                    "proposal_contract",
                ):
                    judge.assert_not_called()
                else:
                    judge.assert_called_once()
                if case == "rejected_structure":
                    rejection = result["rejection"]
                    self.assertEqual(rejection["stage"], "structural_rules")
                    self.assertEqual(
                        rejection["violated_rules"][0]["rule_id"], "HR-01"
                    )
                    self.assertEqual(
                        rejection["violated_rules"][0]["violations"],
                        ({"entity_id": "L1"},),
                    )
                elif case == "proposal_contract":
                    rejection = result["rejection"]
                    self.assertEqual(rejection["stage"], "proposal_contract")
                    self.assertEqual(
                        rejection["violated_rules"][0]["rule_id"],
                        "PROPOSAL_CONTRACT",
                    )
                    self.assertIn("invented_field", rejection["reason"])
                self.assertNotIn("literary_goal", propose.call_args.kwargs)
                self.assertEqual(
                    result["semantic_dimensions"], list(SEMANTIC_DIMENSIONS)
                )

    def test_existing_temp_is_preserved(self) -> None:
        repository = MagicMock()
        repository.get_graph_snapshot.return_value = snapshot("previous accepted result")
        with self.assertRaisesRegex(ValueError, "already exists"):
            run_evaluated_improvement_step(
                repository=repository, target_node_id="L1",
            )
        repository.create_temporary_graph.assert_not_called()
        repository.delete_temporary_graph.assert_not_called()

    def test_accepted_step_can_promote_for_next_loop_step(self) -> None:
        with TemporaryDirectory() as folder, patch(
            "literary_graph_evaluation.openai_session"
        ), patch(
            "literary_graph_evaluation.run_node_improvement"
        ) as propose, patch(
            "literary_graph_evaluation.evaluate_literary_change"
        ) as judge:
            repository = MagicMock()
            repository.graph_id = "story"
            repository.temporary_graph_id = "story_temp"
            before = snapshot("before")
            after = snapshot("after", "story_temp")
            repository.get_graph_snapshot.side_effect = [
                {"nodes": [], "relationships": []}, before, before, after,
            ]
            repository.get_global_overview.return_value = {"letters": []}
            repository.validate_graph.return_value = ValidationReport(
                graph_id="story_temp", results=(),
            )
            proposal = {
                "graph_id": "story",
                "operations": [{
                    "operation": "set_node_property",
                    "node_id": "L1",
                    "property": "description",
                    "value": "after",
                    "reason": "motive",
                }],
            }
            propose.return_value = NodeImprovementResult(
                graph_id="story", target_node_id="L1", round_number=1,
                prompt="prompt", raw_response=json.dumps(proposal), proposal=proposal,
            )
            judge.return_value = {
                "status": "evaluated",
                "judgment": {
                    "improved_dimensions": ["motivational_depth"],
                    "regressed_dimensions": [],
                },
            }
            repository.promote_temporary_graph.return_value = GraphPromotionResult(
                source_graph_id="story", temporary_graph_id="story_temp",
                node_count=1, relationship_count=0,
            )

            result = run_evaluated_improvement_step(
                repository=repository,
                target_node_id="L1",
                output_path=Path(folder) / "step.json",
                promote_accepted=True,
            )

        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["promotion"]["source_graph_id"], "story")
        repository.promote_temporary_graph.assert_called_once_with(
            expected_source_snapshot=before,
        )
        repository.delete_temporary_graph.assert_not_called()

    def test_evaluation_error_is_retried_without_regenerating_proposal(self) -> None:
        with TemporaryDirectory() as folder, patch(
            "literary_graph_evaluation.openai_session"
        ), patch(
            "literary_graph_evaluation.run_node_improvement"
        ) as propose, patch(
            "literary_graph_evaluation.evaluate_literary_change"
        ) as judge:
            repository = MagicMock()
            repository.graph_id = "story"
            repository.temporary_graph_id = "story_temp"
            before = snapshot("before")
            after = snapshot("after", "story_temp")
            repository.get_graph_snapshot.side_effect = [
                {"nodes": [], "relationships": []}, before, before, after,
            ]
            repository.get_global_overview.return_value = {"letters": []}
            repository.validate_graph.return_value = ValidationReport(
                graph_id="story_temp", results=(),
            )
            proposal = {
                "graph_id": "story",
                "operations": [{
                    "operation": "set_node_property",
                    "node_id": "L1",
                    "property": "description",
                    "value": "after",
                    "reason": "motive",
                }],
            }
            propose.return_value = NodeImprovementResult(
                graph_id="story", target_node_id="L1", round_number=1,
                prompt="prompt", raw_response=json.dumps(proposal), proposal=proposal,
            )
            judge.side_effect = [
                {
                    "status": "evaluation_error",
                    "judgment": None,
                    "error": "temporary failure",
                },
                {
                    "status": "evaluated",
                    "judgment": {
                        "improved_dimensions": [],
                        "regressed_dimensions": [],
                    },
                },
            ]

            result = run_evaluated_improvement_step(
                repository=repository,
                target_node_id="L1",
                output_path=Path(folder) / "step.json",
                evaluation_retries=1,
            )

        self.assertEqual(result["status"], "rejected_literary")
        self.assertEqual(len(result["evaluation_attempts"]), 2)
        self.assertEqual(judge.call_count, 2)
        propose.assert_called_once()
        repository.apply_proposal.assert_called_once()

    def test_letters_deactivate_after_two_rounds_without_acceptance(self) -> None:
        repository = MagicMock()
        repository.graph_id = "story"
        repository.get_target_nodes.side_effect = lambda graph_id, node_types, node_ids=None: [
            {"id": node_id, "node_types": ["Letter", "NarrativeNode"]}
            for node_id in (node_ids if node_ids is not None else ("L1", "L2", "L3"))
        ]
        repository.get_context_fingerprint.return_value = "stable"
        repository.temporary_graph_id = "story_temp"
        repository.get_graph_snapshot.return_value = {
            "nodes": [], "relationships": [],
        }
        repository.get_local_context.side_effect = lambda graph_id, target_node_id: {
            "target_node_id": target_node_id,
        }
        repository.get_global_overview.return_value = {"version": 1}
        with TemporaryDirectory() as folder, patch(
            "literary_graph_evaluation.run_evaluated_improvement_step",
            return_value={"status": "no_proposal", "promotion": None},
        ) as step:
            result = run_improvement_loop(
                repository=repository,
                target_node_ids=("L1", "L2"),
                max_rounds=4,
                output_path=Path(folder) / "loop.csv",
            )
            created_names = [item.name for item in Path(folder).iterdir()]

        self.assertEqual(result["status"], "converged")
        self.assertEqual(result["stop_reason"], "all_targets_inactive")
        self.assertEqual(result["rounds_completed"], 2)
        self.assertEqual([item["attempted_count"] for item in result["rounds"]], [2, 2])
        self.assertEqual(step.call_count, 4)
        self.assertTrue(all(call.kwargs["promote_accepted"] for call in step.call_args_list))
        self.assertTrue(all(call.kwargs["evaluation_retries"] == 1
                            for call in step.call_args_list))
        self.assertTrue(all(not call.kwargs["write_output"]
                            for call in step.call_args_list))
        self.assertEqual(created_names, ["loop.csv"])
        self.assertTrue(all(
            not state["active"] for state in result["target_states"].values()
        ))
        self.assertTrue(all(
            state["consecutive_attempts_without_acceptance"] == 2
            for state in result["target_states"].values()
        ))

    def test_context_change_reactivates_an_inactive_letter(self) -> None:
        repository = MagicMock()
        repository.graph_id = "story"
        repository.get_target_nodes.side_effect = lambda graph_id, node_types, node_ids=None: [
            {"id": node_id, "node_types": ["Letter", "NarrativeNode"]}
            for node_id in (node_ids if node_ids is not None else ("L1", "L2", "L3"))
        ]
        repository.get_context_fingerprint.return_value = "stable"
        repository.temporary_graph_id = "story_temp"
        repository.get_graph_snapshot.return_value = {
            "nodes": [], "relationships": [],
        }
        repository.get_local_context.return_value = {"target_node_id": "L1"}
        repository.get_global_overview.side_effect = [
            {"version": 1},
            {"version": 2},
        ]
        with TemporaryDirectory() as folder, patch(
            "literary_graph_evaluation.run_evaluated_improvement_step"
        ) as step:
            step.side_effect = [
                {"status": "no_proposal", "promotion": None},
                {"status": "accepted", "promotion": {}},
                {"status": "no_proposal", "promotion": None},
                {"status": "accepted", "promotion": {}},
            ]
            result = run_improvement_loop(
                repository=repository,
                target_node_ids=("L1", "L2"),
                max_rounds=2,
                output_path=Path(folder) / "loop.csv",
            )

        self.assertEqual(result["status"], "max_rounds_reached")
        self.assertTrue(result["target_states"]["L1"]["active"])
        self.assertEqual(result["target_states"]["L1"]["reactivation_count"], 1)
        self.assertEqual(result["target_states"]["L1"][
            "consecutive_attempts_without_acceptance"
        ], 0)
        self.assertEqual(
            result["rounds"][1]["reactivations"],
            [{
                "target_node_id": "L1",
                "trigger": "accepted:L2",
                "reasons": ["global_overview_changed"],
            }],
        )

    def test_evaluation_errors_continue_and_do_not_deactivate_letter(self) -> None:
        repository = MagicMock()
        repository.graph_id = "story"
        repository.get_target_nodes.side_effect = lambda graph_id, node_types, node_ids=None: [
            {"id": node_id, "node_types": ["Letter", "NarrativeNode"]}
            for node_id in (node_ids if node_ids is not None else ("L1", "L2", "L3"))
        ]
        repository.get_context_fingerprint.return_value = "stable"
        repository.temporary_graph_id = "story_temp"
        repository.get_graph_snapshot.return_value = {
            "nodes": [], "relationships": [],
        }
        with TemporaryDirectory() as folder, patch(
            "literary_graph_evaluation.run_evaluated_improvement_step",
            return_value={"status": "evaluation_error"},
        ) as step:
            result = run_improvement_loop(
                repository=repository,
                target_node_ids=("L1",),
                max_rounds=2,
                output_path=Path(folder) / "loop.csv",
            )

        self.assertEqual(result["status"], "max_rounds_reached")
        self.assertEqual(result["stop_reason"], "max_rounds")
        self.assertEqual(step.call_count, 2)
        self.assertEqual(
            [item["evaluation_error_count"] for item in result["rounds"]],
            [1, 1],
        )
        self.assertTrue(result["target_states"]["L1"]["active"])
        self.assertEqual(
            result["target_states"]["L1"][
                "consecutive_attempts_without_acceptance"
            ],
            0,
        )


@unittest.skipUnless(
    os.getenv("RUN_LITERARY_EVALUATION_INTEGRATION") == "1",
    "Set RUN_LITERARY_EVALUATION_INTEGRATION=1 for OpenAI and Neo4j.",
)
class TestLiveLiteraryEvaluation(unittest.TestCase):
    def test_evaluated_improvement_step(self) -> None:
        with NarrativeGraphRepository.from_config() as repository:
            original = repository.get_graph_snapshot(repository.graph_id)
            result = run_evaluated_improvement_step(
                repository=repository, target_node_id="L1",
            )
            print(f"\nLiterary evaluation: {result['status']}\nReport: {result['output_path']}")
            self.assertEqual(repository.get_graph_snapshot(repository.graph_id), original)
            self.assertNotEqual(result["status"], "evaluation_error", result.get("evaluation"))
            self.assertTrue(Path(result["output_path"]).is_file())
            if result["status"] == "accepted":
                self.assertTrue(result["validation"]["passed"])
                self.assertTrue(repository.get_graph_snapshot(repository.temporary_graph_id)["nodes"])
            else:
                self.assertFalse(repository.get_graph_snapshot(repository.temporary_graph_id)["nodes"])


@unittest.skipUnless(
    os.getenv("RUN_FULL_IMPROVEMENT_LOOP_INTEGRATION") == "1",
    "Set RUN_FULL_IMPROVEMENT_LOOP_INTEGRATION=1 for the full live loop.",
)
class TestLiveFullImprovementLoop(unittest.TestCase):
    def test_all_target_types_once_per_round(self) -> None:
        """Run the real end-to-end loop with Neo4j and OpenAI API calls."""

        config = Neo4jConfig.from_json()
        with NarrativeGraphRepository.from_config() as repository:
            initial_targets = repository.get_target_nodes(repository.graph_id, TARGET_NODE_TYPES)
            if not initial_targets:
                self.skipTest("The configured graph has no eligible target nodes")
            result = run_improvement_loop(
                repository=repository,
                max_rounds=config.max_rounds,
                inactivity_patience=config.inactivity_patience,
            )

            output_path = Path(result["output_path"])
            with output_path.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
            print(
                "\nFull improvement loop: "
                f"{result['status']}\nReport: {output_path}"
            )

            self.assertIn(
                result["status"],
                {"converged", "max_rounds_reached", "no_targets"},
            )
            self.assertEqual(result["target_node_types"], list(TARGET_NODE_TYPES))
            self.assertEqual(result["rounds"][0]["target_node_ids"],
                             [node["id"] for node in initial_targets])
            self.assertEqual(set(result["target_node_ids"]), {
                node["id"] for node in repository.get_target_nodes(repository.graph_id, TARGET_NODE_TYPES)
            })
            self.assertEqual(result["max_rounds"], config.max_rounds)
            self.assertEqual(result["inactivity_patience"], config.inactivity_patience)
            self.assertGreaterEqual(result["rounds_completed"], 1)
            self.assertLessEqual(result["rounds_completed"], config.max_rounds)
            self.assertTrue(output_path.is_file())
            self.assertEqual(output_path.suffix, ".csv")
            self.assertTrue(rows)
            self.assertEqual(rows[-1]["row_type"], "run")
            self.assertEqual(rows[-1]["run_status"], result["status"])
            self.assertEqual(max(int(row["round_number"]) for row in rows
                                 if row["round_number"]), result["rounds_completed"])
            self.assertFalse(
                output_path.parent.joinpath(
                    f"{output_path.stem}_steps"
                ).exists()
            )
            self.assertFalse(
                repository.get_graph_snapshot(repository.temporary_graph_id)["nodes"]
            )

            for round_report in result["rounds"]:
                visited = [step["target_node_id"] for step in round_report["steps"]]
                self.assertEqual(visited, round_report["target_node_ids"])
                self.assertEqual(len(visited), len(set(visited)))
                for step_report in round_report["steps"]:
                    if step_report["status"] in {"skipped_inactive", "skipped_removed"}:
                        continue
                    self.assertIsNone(step_report["output_path"])
                    proposal = step_report["proposal_result"]
                    self.assertEqual(proposal["target_node_id"], step_report["target_node_id"])
                    sampled = proposal["sampled_neighbor_ids"]
                    self.assertLessEqual(len(sampled), repository.max_neighbor_nodes)
                    self.assertEqual(len(sampled), len(set(sampled)))
                    if step_report["status"] == "rejected_structure":
                        self.assertIsNotNone(step_report["rejection"])
                        self.assertTrue(
                            step_report["rejection"]["violated_rules"]
                        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
