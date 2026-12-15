"""Generic target discovery, sampled contexts, and one visit per round."""

from copy import deepcopy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from literary_graph_evaluation import run_improvement_loop
from narrative_graph_improver import (
    DEFAULT_MAX_NEIGHBOR_NODES, TARGET_NODE_TYPES, LOCAL_CONTEXT_QUERY,
    GraphEntityNotFoundError, InvalidModelResponseError, NarrativeGraphRepository,
    Neo4jConfig, build_improvement_prompt, run_node_improvement,
    schema_contract_as_text, validate_target_node_types,
)


def node(node_id, kind):
    return {"id": node_id, "node_types": ["NarrativeNode", kind]}


class TestGenericNodeContext(unittest.TestCase):
    def setUp(self):
        self.driver = MagicMock()
        self.repository = NarrativeGraphRepository(self.driver, "database", "story")

    def test_discovery_is_unique_and_ordered_by_configured_types(self):
        self.driver.execute_query.return_value = ([
            node("C2", "Character"), node("E1", "Event"), node("L1", "Letter"),
            node("E1", "Event"), node("C1", "Character"),
        ], None, None)
        targets = self.repository.get_target_nodes("story", ("Event", "Character", "Letter"))
        self.assertEqual([item["id"] for item in targets], ["E1", "C1", "C2", "L1"])
        params = self.driver.execute_query.call_args.kwargs["parameters_"]
        self.assertEqual(params["graph_id"], "story")
        self.assertIsNone(params["node_ids"])

    def test_schema_types_can_be_replaced_without_a_new_prompt(self):
        contract = schema_contract_as_text()
        for kind in ("Letter", "Event", "Emotion", "Character", "Place", "Secret"):
            with self.subTest(kind=kind):
                self.assertEqual(validate_target_node_types((kind,)), (kind,))
                prompt = build_improvement_prompt(
                    schema_contract=contract, global_overview={"letters": []},
                    target_node_id="N1", round_number=1,
                    local_context={"focus_node": node("N1", kind)},
                )
                self.assertIn(contract, prompt)
                self.assertIn(f'"{kind}"', prompt)
                self.assertIn('"target_node_id"', prompt)
                self.assertNotIn("target_letter_id", prompt)
        for invalid in ((), ("Event", "Event"), ("Unknown",), "Event", ("NarrativeNode",)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_target_node_types(invalid)

    def test_context_projection_uses_schema_and_caps_neighbor_payloads(self):
        context = {
            "focus_node": {"node_types": ["NarrativeNode", "Event"], "properties": {
                "id": "E1", "graph_id": "story", "description": "complete target",
                "unknown": "excluded",
            }},
            "connected_nodes": [{**node("C1", "Character"), "properties": {
                "id": "C1", "description": "x" * 900, "objective": "Investigate",
                "unknown": "excluded", "traits": ["trait"] * 30,
            }}],
            "relationships": [{"id": "r1", "relationship_type": "WROTE",
                               "semantic_properties": {"certainty": "certain", "unknown": 1}}],
        }
        self.driver.execute_query.return_value = ([{"local_context": context}], None, None)
        result = self.repository.get_local_context("story", "E1")
        neighbor = result["connected_nodes"][0]
        self.assertEqual(len(neighbor["description"]), 320)
        self.assertEqual(len(neighbor["relevant_properties"]["traits"]), 20)
        self.assertEqual(neighbor["relevant_properties"]["objective"], "Investigate")
        self.assertNotIn("unknown", result["focus_node"]["properties"])
        self.assertNotIn("unknown", neighbor["relevant_properties"])
        self.assertEqual(result["relationships"][0]["semantic_properties"], {"certainty": "certain"})
        params = self.driver.execute_query.call_args.kwargs["parameters_"]
        self.assertEqual(params["max_neighbor_nodes"], 10)
        self.assertEqual(params["target_node_id"], "E1")

    def test_sampling_query_limits_unique_nodes_before_materializing_relations(self):
        # Sampling edges would overweight a neighbor with parallel relationships.
        self.assertLess(LOCAL_CONTEXT_QUERY.index("WITH DISTINCT neighbor"),
                        LOCAL_CONTEXT_QUERY.index("LIMIT $max_neighbor_nodes"))
        self.assertLess(LOCAL_CONTEXT_QUERY.index("LIMIT $max_neighbor_nodes"),
                        LOCAL_CONTEXT_QUERY.index("properties(neighbor)"))
        self.assertIn("UNWIND neighbors AS neighbor", LOCAL_CONTEXT_QUERY)
        self.assertIn("ORDER BY rand()", LOCAL_CONTEXT_QUERY)
        self.assertIn("neighbor:NarrativeNode {graph_id: $graph_id}", LOCAL_CONTEXT_QUERY)

    def test_isolated_target_and_missing_target(self):
        self.driver.execute_query.return_value = ([{"local_context": {
            "focus_node": {"node_types": ["Emotion", "NarrativeNode"], "properties": {"id": "M1"}},
            "connected_nodes": [], "relationships": [],
        }}], None, None)
        context = self.repository.get_local_context("story", "M1")
        self.assertEqual(context["connected_nodes"], [])
        self.driver.execute_query.return_value = ([], None, None)
        with self.assertRaises(GraphEntityNotFoundError):
            self.repository.get_local_context("story", "absent")

    def test_full_context_fingerprint_is_order_independent_and_sees_unsampled_changes(self):
        original = {"focus": {"id": "E1"}, "node_types": ["Event", "NarrativeNode"],
                    "neighborhood": [
                        {"id": "C1", "node_types": ["Character", "NarrativeNode"], "description": "old"},
                        {"id": "M1", "node_types": ["Emotion", "NarrativeNode"]},
                    ]}
        reordered = deepcopy(original)
        reordered["node_types"].reverse()
        reordered["neighborhood"].reverse()
        reordered["neighborhood"][1]["node_types"].reverse()
        changed = deepcopy(original)
        changed["neighborhood"][0]["description"] = "new"
        self.driver.execute_query.side_effect = [([item], None, None)
                                                for item in (original, reordered, changed)]
        first = self.repository.get_context_fingerprint("story", "E1")
        self.assertEqual(first, self.repository.get_context_fingerprint("story", "E1"))
        self.assertNotEqual(first, self.repository.get_context_fingerprint("story", "E1"))

    def test_overview_defaults_to_all_story_letters_not_target_ids(self):
        self.driver.execute_query.return_value = ([{"compact_graph_overview": {"letters": []}}], None, None)
        self.repository.get_global_overview("story")
        self.assertIsNone(self.driver.execute_query.call_args.kwargs["parameters_"]["letter_ids"])

    def test_config_defaults_custom_limit_and_invalid_limits(self):
        base = {"uri": "example", "username": "user", "password": "secret", "database": "neo4j",
                "graph_id": "story", "model": "model", "reasoning_effort": "low"}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(base), encoding="utf-8")
            config = Neo4jConfig.from_json(path)
            self.assertEqual(config.max_neighbor_nodes, DEFAULT_MAX_NEIGHBOR_NODES)
            self.assertNotIn(base["password"], repr(config))
            for value in (4, 0, -1, True, 1.5, "10"):
                path.write_text(json.dumps({**base, "max_neighbor_nodes": value}), encoding="utf-8")
                if value == 4:
                    self.assertEqual(Neo4jConfig.from_json(path).max_neighbor_nodes, 4)
                else:
                    with self.subTest(value=value), self.assertRaises(ValueError):
                        Neo4jConfig.from_json(path)

    def test_proposal_target_is_checked_and_sample_is_recorded(self):
        repository = MagicMock(graph_id="story")
        repository.get_local_context.return_value = {
            "focus_node": node("E1", "Event"), "connected_nodes": [node("C1", "Character")],
        }
        thread = MagicMock()
        proposal = {"graph_id": "story", "target_node_id": "E1", "round_number": 1, "operations": []}
        thread.run.return_value = SimpleNamespace(final_response=json.dumps(proposal))
        args = dict(repository=repository, thread=thread, schema_contract=schema_contract_as_text(),
                    target_node_id="E1", round_number=1)
        result = run_node_improvement(**args)
        self.assertEqual(result.sampled_neighbor_ids, ("C1",))
        self.assertIn("Event", result.target_node_types)
        for wrong in ({"target_node_id": "E2"}, {"graph_id": "another"}, {"round_number": 2}):
            thread.run.return_value.final_response = json.dumps({**proposal, **wrong})
            with self.subTest(wrong=wrong), self.assertRaises(InvalidModelResponseError):
                run_node_improvement(**args)

    def test_run_settings_load_defaults_and_validate_positive_integers(self):
        base = {"uri": "example", "username": "user", "password": "secret",
                "database": "neo4j", "graph_id": "story", "model": "model",
                "reasoning_effort": "low"}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(base), encoding="utf-8")
            config = Neo4jConfig.from_json(path)
            self.assertEqual((config.letter_count, config.max_rounds,
                              config.inactivity_patience), (3, 3, 2))
            settings = {"letter_count": 12, "max_rounds": 6, "inactivity_patience": 6}
            path.write_text(json.dumps({**base, **settings}), encoding="utf-8")
            config = Neo4jConfig.from_json(path)
            self.assertEqual((config.letter_count, config.max_rounds,
                              config.inactivity_patience), (12, 6, 6))
            for name in settings:
                for invalid in (0, -1, True, 1.5, "6", None):
                    path.write_text(json.dumps({**base, **settings, name: invalid}),
                                    encoding="utf-8")
                    with self.subTest(name=name, invalid=invalid), self.assertRaises(ValueError):
                        Neo4jConfig.from_json(path)


class TestRoundNodeLoop(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "loop.csv"
        self.repository = MagicMock()
        self.repository.graph_id = "story"
        self.repository.temporary_graph_id = "story_temp"
        self.repository.get_graph_snapshot.return_value = {"nodes": [], "relationships": []}
        self.targets = [node("L1", "Letter"), node("E1", "Event"),
                        node("M1", "Emotion"), node("C1", "Character")]
        self.repository.get_target_nodes.side_effect = lambda *args: deepcopy(self.targets)
        self.repository.get_context_fingerprint.return_value = "stable"
        self.repository.get_global_overview.return_value = {"letters": []}

    def run_loop(self, **kwargs):
        return run_improvement_loop(repository=self.repository, output_path=self.path, **kwargs)

    def test_temporary_graph_is_cleared_once_before_each_round(self):
        events = []
        self.repository.get_graph_snapshot.return_value = {"nodes": [{"id": "stale"}]}
        self.repository.clear_temporary_graph.side_effect = lambda: events.append("clear")

        def improve(**kwargs):
            events.append(kwargs["target_node_id"])
            return {"status": "no_proposal"}

        with patch("literary_graph_evaluation.run_evaluated_improvement_step", side_effect=improve):
            self.run_loop(max_rounds=2, inactivity_patience=10)
        self.assertEqual(events, ["clear", "L1", "E1", "M1", "C1"] * 2)
        self.repository.get_graph_snapshot.assert_not_called()

    def test_clear_temporary_graph_sends_one_delete_query_without_reading(self):
        driver = MagicMock()
        driver.execute_query.return_value = ([], None, None)
        repository = NarrativeGraphRepository(driver, "database", "story")
        repository.clear_temporary_graph()
        driver.execute_query.assert_called_once_with(
            "MATCH (n {graph_id: $temporary_graph_id}) DETACH DELETE n",
            parameters_={"temporary_graph_id": "story_temp"},
            database_="database", routing_="w",
        )

    def test_all_eight_targets_are_visited_once_per_round_in_order(self):
        self.targets += [node("L2", "Letter"), node("L3", "Letter"),
                         node("E2", "Event"), node("C2", "Character")]
        expected = [item["id"] for item in self.targets]
        with patch("literary_graph_evaluation.run_evaluated_improvement_step",
                   side_effect=lambda **kwargs: {"status": "no_proposal"}) as step:
            result = self.run_loop(max_rounds=2, inactivity_patience=10)
        ids = [call.kwargs["target_node_id"] for call in step.call_args_list]
        self.assertEqual(ids, expected * 2)
        for round_report in result["rounds"]:
            self.assertEqual(round_report["target_node_ids"], expected)
            self.assertEqual([item["target_node_id"] for item in round_report["steps"]], expected)
            self.assertEqual(round_report["attempted_count"], 8)
        self.assertEqual(result["next_target_node_id"], "L1")
        self.assertEqual(self.repository.get_target_nodes.call_args.args[1], TARGET_NODE_TYPES)
        with self.path.open(encoding="utf-8-sig", newline="") as file:
            starts = [row for row in csv.DictReader(file)
                      if row["row_type"] == "node_iteration" and row["node_iteration_status"] == "running"]
        self.assertEqual(len({row["step_id"] for row in starts}), 16)
        self.assertEqual([int(row["step_number"]) for row in starts], list(range(1, 17)))

    def test_target_list_is_discovered_again_at_the_start_of_each_round(self):
        def improve(**kwargs):
            # Simulate a node appearing between rounds without an accepted step.
            if kwargs["target_node_id"] == "C1" and len(self.targets) == 4:
                self.targets.append(node("E2", "Event"))
            return {"status": "no_proposal"}
        with patch("literary_graph_evaluation.run_evaluated_improvement_step",
                   side_effect=improve):
            result = self.run_loop(max_rounds=2, inactivity_patience=10)
        self.assertEqual(result["rounds"][0]["target_node_ids"], ["L1", "E1", "M1", "C1"])
        self.assertEqual(result["rounds"][1]["target_node_ids"], ["L1", "E1", "M1", "C1", "E2"])
        self.assertEqual([item["attempted_count"] for item in result["rounds"]], [4, 5])

    def test_no_acceptance_for_two_rounds_stops_the_whole_loop(self):
        with patch("literary_graph_evaluation.run_evaluated_improvement_step",
                   return_value={"status": "no_proposal"}) as step:
            result = self.run_loop(max_rounds=5)
        self.assertEqual(step.call_count, 8)
        self.assertEqual(result["rounds_completed"], 2)
        self.assertEqual(result["stop_reason"], "all_targets_inactive")
        self.repository.get_local_context.assert_not_called()

    def test_twelve_letters_get_six_attempts_with_six_round_patience(self):
        self.targets = [node(f"L{number}", "Letter") for number in range(1, 13)]
        expected = [item["id"] for item in self.targets]
        with patch("literary_graph_evaluation.run_evaluated_improvement_step",
                   return_value={"status": "no_proposal"}) as step:
            result = self.run_loop(max_rounds=6, inactivity_patience=6)
        self.assertEqual(result["rounds_completed"], 6)
        self.assertEqual(step.call_count, 72)
        self.assertEqual([call.kwargs["target_node_id"] for call in step.call_args_list],
                         expected * 6)
        self.assertEqual([item["attempted_count"] for item in result["rounds"]], [12] * 6)
        self.assertTrue(all(state["deactivated_in_round"] == 6
                            for state in result["target_states"].values()))

    def test_removed_targets_are_skipped_and_additions_wait_until_next_round(self):
        def improve(**kwargs):
            if kwargs["target_node_id"] == "L1":
                self.targets = [node("M1", "Emotion"), node("C1", "Character"), node("E2", "Event")]
                return {"status": "accepted", "promotion": {}}
            return {"status": "no_proposal"}
        with patch("literary_graph_evaluation.run_evaluated_improvement_step", side_effect=improve) as step:
            result = self.run_loop(max_rounds=2)
        self.assertEqual([call.kwargs["target_node_id"] for call in step.call_args_list],
                         ["L1", "M1", "C1", "M1", "C1", "E2"])
        first, second = result["rounds"]
        self.assertNotIn("E2", first["target_node_ids"])
        self.assertEqual(first["skipped_removed_count"], 1)
        self.assertEqual(first["steps"][1], {"target_node_id": "E1", "status": "skipped_removed"})
        self.assertEqual(second["target_node_ids"], ["M1", "C1", "E2"])
        self.assertTrue(result["target_states"]["L1"]["removed"])
        self.assertTrue(result["target_states"]["E1"]["removed"])
        self.assertEqual(result["next_target_node_id"], "E2")

    def test_true_context_changes_reactivate_targets_without_random_samples(self):
        versions = {item["id"]: "old" for item in self.targets}
        self.repository.get_context_fingerprint.side_effect = lambda graph, target: versions[target]
        def improve(**kwargs):
            if kwargs["target_node_id"] == "E1":
                versions["L1"] = "new"
                return {"status": "accepted", "promotion": {}}
            return {"status": "no_proposal"}
        with patch("literary_graph_evaluation.run_evaluated_improvement_step", side_effect=improve) as step:
            result = self.run_loop(max_rounds=1, inactivity_patience=1)
        self.assertEqual(result["target_states"]["L1"]["reactivation_count"], 1)
        self.assertEqual(result["rounds"][0]["reactivations"][0]["reasons"], ["local_context_changed"])
        self.repository.get_local_context.assert_not_called()
        self.assertEqual([call.kwargs["target_node_id"] for call in step.call_args_list].count("L1"), 1)
        self.assertTrue(result["target_states"]["L1"]["active"])

    def test_new_target_keeps_loop_running_when_all_original_targets_are_removed(self):
        self.targets = [node("E1", "Event")]
        def improve(**kwargs):
            if kwargs["target_node_id"] == "E1":
                self.targets = [node("E2", "Event")]
                return {"status": "accepted", "promotion": {}}
            return {"status": "no_proposal"}
        with patch("literary_graph_evaluation.run_evaluated_improvement_step", side_effect=improve) as step:
            result = self.run_loop(max_rounds=2)
        self.assertEqual([call.kwargs["target_node_id"] for call in step.call_args_list], ["E1", "E2"])
        self.assertEqual([r["target_node_ids"] for r in result["rounds"]], [["E1"], ["E2"]])
        self.assertEqual(result["status"], "max_rounds_reached")

    def test_inactive_target_reactivated_before_its_turn_can_run_that_round(self):
        self.targets = self.targets[:2]
        version = ["old"]
        self.repository.get_context_fingerprint.side_effect = lambda graph, target: version[0]
        def improve(**kwargs):
            if kwargs["target_node_id"] == "L1":
                if kwargs["round_number"] == 2:
                    version[0] = "new"
                return {"status": "accepted", "promotion": {}}
            return {"status": "no_proposal"}
        with patch("literary_graph_evaluation.run_evaluated_improvement_step", side_effect=improve) as step:
            result = self.run_loop(max_rounds=2, inactivity_patience=1)
        self.assertEqual([call.kwargs["target_node_id"] for call in step.call_args_list],
                         ["L1", "E1", "L1", "E1"])
        self.assertEqual(result["target_states"]["E1"]["reactivation_count"], 1)
        self.assertEqual(result["rounds"][1]["reactivations"][0]["trigger"], "accepted:L1")

    def test_deleted_and_recreated_id_waits_until_next_round(self):
        self.targets = [node("L1", "Letter"), node("M1", "Emotion"), node("E1", "Event")]
        def improve(**kwargs):
            if kwargs["round_number"] == 1:
                if kwargs["target_node_id"] == "L1":
                    self.targets.pop()
                elif kwargs["target_node_id"] == "M1":
                    self.targets.append(node("E1", "Event"))
                return {"status": "accepted", "promotion": {}}
            return {"status": "no_proposal"}
        with patch("literary_graph_evaluation.run_evaluated_improvement_step", side_effect=improve) as step:
            result = self.run_loop(max_rounds=2)
        self.assertEqual([call.kwargs["target_node_id"] for call in step.call_args_list],
                         ["L1", "M1", "L1", "M1", "E1"])
        self.assertEqual(result["rounds"][0]["steps"][-1]["status"], "skipped_removed")

    def test_empty_target_set_and_all_targets_deleted_stop_cleanly(self):
        self.targets = []
        result = self.run_loop()
        self.assertEqual(result["stop_reason"], "no_target_nodes")
        self.assertEqual(result["rounds_completed"], 0)
        self.targets = [node("E1", "Event")]
        def delete(**kwargs):
            self.targets = []
            return {"status": "accepted", "promotion": {}}
        with patch("literary_graph_evaluation.run_evaluated_improvement_step", side_effect=delete):
            result = self.run_loop()
        self.assertEqual(result["stop_reason"], "no_target_nodes")
        self.assertIsNone(result["next_target_node_id"])

    def test_types_without_nodes_are_reported_and_do_not_block_others(self):
        self.targets = [node("C1", "Character")]
        with patch("literary_graph_evaluation.run_evaluated_improvement_step",
                   return_value={"status": "no_proposal"}) as step:
            result = self.run_loop(max_rounds=1)
        self.assertEqual(step.call_count, 1)
        self.assertEqual(result["missing_target_node_types"], ["Letter", "NarrativeGoal", "Emotion"])
        self.assertEqual(result["target_node_ids"], ["C1"])

    def test_inactive_target_is_skipped_without_repeating_another_target(self):
        self.targets = self.targets[:2]
        def improve(**kwargs):
            return {"status": "no_proposal" if kwargs["target_node_id"] == "L1" else "evaluation_error"}
        with patch("literary_graph_evaluation.run_evaluated_improvement_step", side_effect=improve) as step:
            result = self.run_loop(max_rounds=2, inactivity_patience=1)
        self.assertEqual([call.kwargs["target_node_id"] for call in step.call_args_list],
                         ["L1", "E1", "E1"])
        self.assertEqual(result["rounds"][0]["attempted_count"], 2)
        self.assertEqual(result["rounds"][1]["attempted_count"], 1)
        self.assertEqual(result["rounds"][1]["skipped_inactive_count"], 1)
        self.assertEqual(result["rounds"][1]["steps"][0]["status"], "skipped_inactive")
        self.assertEqual(result["next_target_node_id"], "E1")

    def test_invalid_inputs_fail_before_any_model_calls(self):
        for kwargs in ({"max_rounds": 0}, {"inactivity_patience": True},
                       {"target_node_types": ("unknown",)}, {"target_node_ids": ("L1", "L1")},
                       {"target_node_ids": ("absent",)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_loop(**kwargs)


if __name__ == "__main__":
    unittest.main()
