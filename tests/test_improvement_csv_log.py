"""Exercise immediate CSV logging with no live LLM or database calls."""

from contextlib import contextmanager, ExitStack
import csv
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from improvement_csv_log import CSV_COLUMNS, ImprovementCSVLog, LoopExceptionLog
from literary_graph_evaluation import run_improvement_loop
from narrative_graph_improver import (
    AppliedOperation, GraphPromotionResult, NarrativeGraphRepository,
    ProposalValidationError, SEMANTIC_DIMENSIONS, run_node_improvement,
)


def snapshot(description, graph_id):
    return {"nodes": [{"id": "L1", "labels": ["Letter"], "properties": {
        "id": "L1", "graph_id": graph_id, "description": description,
    }}], "relationships": []}


class TestImprovementCSV(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.folder = Path(self.stack.enter_context(TemporaryDirectory()))
        self.path = self.folder / "loop.csv"
        self.driver = MagicMock()
        self.repository = NarrativeGraphRepository(self.driver, "database", "story")
        self.stack.enter_context(patch.object(self.repository, "clear_temporary_graph"))
        self.before = snapshot("before", "story")
        self.stack.enter_context(patch.object(self.repository, "get_target_nodes", return_value=[
            {"id": "L1", "node_types": ["Letter"]},
        ]))
        self.temporary = {"nodes": [], "relationships": []}
        self.stack.enter_context(patch.object(
            self.repository, "get_graph_snapshot",
            side_effect=lambda graph: self.before if graph == "story" else self.temporary,
        ))
        self.stack.enter_context(patch.object(self.repository, "get_global_overview", return_value={}))
        self.stack.enter_context(patch.object(self.repository, "get_local_context", return_value={}))
        self.create = self.stack.enter_context(patch.object(
            self.repository, "create_temporary_graph", side_effect=self.create_temp,
        ))
        self.apply = self.stack.enter_context(patch.object(
            self.repository, "apply_proposal", side_effect=self.apply_candidate,
        ))
        self.delete = self.stack.enter_context(patch.object(self.repository, "delete_temporary_graph"))
        self.promote = self.stack.enter_context(patch.object(
            self.repository, "promote_temporary_graph", return_value=GraphPromotionResult(
                "story", "story_temp", 1, 0, source_node_count=1,
            ),
        ))
        self.rules = [{"id": f"HR-0{i}", "title": f"Rule {i}", "type": "error",
                       "cypher_query": "RETURN 1"} for i in range(1, 4)]
        self.stack.enter_context(patch("narrative_graph_improver._load_validation_rules", return_value=self.rules))
        self.driver.execute_query.return_value = ([], None, None)
        self.proposal = {"graph_id": "story", "target_node_id": "L1", "round_number": 1, "operations": [{
            "operation": "set_node_property", "node_id": "L1", "property": "description",
            "value": "after", "reason": "Improve motive",
        }]}
        dimensions = {key: {"before_score": 3, "after_score": 4,
                           "before_evidence": "L1 before", "after_evidence": "L1 after",
                           "reason": "Stronger motive"} for key in SEMANTIC_DIMENSIONS}
        self.judgment = {"dimensions": dimensions, "reason": "Improved"}
        self.thread = MagicMock()
        self.responses(self.proposal, self.judgment)

        @contextmanager
        def fake_thread(*, log_fields=None, model_key="proposer_model"):
            if log_fields is not None:
                log_fields[model_key] = "test-model"
            yield self.thread

        self.factory = self.stack.enter_context(patch(
            "literary_graph_evaluation.openai_session", side_effect=fake_thread,
        ))

    def responses(self, *values):
        self.thread.run.side_effect = [value if isinstance(value, Exception) else
                                      SimpleNamespace(final_response=json.dumps(value))
                                      for value in values]

    def create_temp(self):
        self.temporary = snapshot("before", "story_temp")

    def apply_candidate(self, proposal):
        self.temporary = snapshot("after", "story_temp")
        return (AppliedOperation(0, "set_node_property", 1),)

    def run_loop(self, **kwargs):
        return run_improvement_loop(repository=self.repository, target_node_ids=("L1",),
                                    max_rounds=1, output_path=self.path, **kwargs)

    def rows(self, row_type=None):
        with self.path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            self.assertEqual(reader.fieldnames, list(CSV_COLUMNS))
            return [row for row in reader if row_type is None or row["row_type"] == row_type]

    def test_success_rows_follow_execution_and_only_fill_their_own_columns(self):
        report = self.run_loop()
        rows = self.rows()
        self.assertEqual([r["row_type"] for r in rows], [
            "run", "node_iteration", "proposal", "temporary_graph", "proposal_apply",
            "validation_query", "validation_query", "validation_query", "judge",
            "transfer", "node_iteration", "run",
        ])
        allowed = {
            "run": {"run_status", "stop_reason"},
            "node_iteration": {"node_iteration_status", "step_error_message"},
            "proposal": {"proposer_status", "proposer_model", "candidate_operation_count",
                         "prompt_word_count", "prompt_char_count",
                         "proposed_node_count", "proposed_relationship_count"},
            "temporary_graph": {"temp_graph_create_status"},
            "proposal_apply": {"proposal_apply_status", "graph_operation_count",
                               "proposed_node_count", "proposed_relationship_count"},
            "validation_query": {"query_sequence", "query_id", "query_title", "query_type",
                                 "query_status", "violation_Query_count", "violation_summary"},
            "judge": {"judge_status", "judge_model", "judge_attempt_count", "judge_verdict",
                      "prompt_word_count", "prompt_char_count",
                      *(f"{dimension}_{suffix}" for dimension in SEMANTIC_DIMENSIONS
                        for suffix in ("before_score", "after_score", "delta"))},
            "transfer": {"transfer_status", "source_node_count", "temporary_node_count",
                         "node_count_delta", "source_relationship_count",
                         "temporary_relationship_count", "relationship_count_delta",
                         "proposed_node_count", "proposed_relationship_count"},
        }
        common = {"target_node_types", "attempt_in_round", "step_number", "run_id", "graph_id", "row_type", "round_number", "target_node_id", "step_id",
                  "started_at_utc", "ended_at_utc", "error_message"}
        for row in rows:
            self.assertNotIn(None, row)
            self.assertEqual(row["graph_id"], "story")
            self.assertEqual({key for key, value in row.items() if value} - common
                             - allowed[row["row_type"]], set())
            for key in ("started_at_utc", "ended_at_utc"):
                if row[key]:
                    self.assertIsNotNone(datetime.fromisoformat(row[key]).tzinfo)
            if row["row_type"] != "run":
                self.assertEqual(row["target_node_id"], "L1")
                self.assertEqual(row["round_number"], "1")
        self.assertEqual(rows[0]["run_status"], "running")
        self.assertEqual(rows[-1]["run_status"], report["status"])
        self.assertEqual(rows[-2]["node_iteration_status"], "accepted")
        self.assertEqual([r["query_id"] for r in self.rows("validation_query")],
                         [rule["id"] for rule in self.rules])
        self.assertEqual(self.rows("proposal")[0]["candidate_operation_count"], "1")
        self.assertEqual(self.rows("proposal_apply")[0]["graph_operation_count"], "1")
        transfer = self.rows("transfer")[0]
        self.assertEqual([transfer[key] for key in (
            "source_node_count", "temporary_node_count", "node_count_delta",
            "source_relationship_count", "temporary_relationship_count", "relationship_count_delta",
        )], ["1", "1", "0", "0", "0", "0"])
        judge = self.rows("judge")[0]
        self.assertEqual(judge["judge_model"], "test-model")
        for dimension in SEMANTIC_DIMENSIONS:
            self.assertEqual(judge[f"{dimension}_before_score"], "3")
            self.assertEqual(judge[f"{dimension}_after_score"], "4")
            self.assertEqual(judge[f"{dimension}_delta"], "1")
        self.assertFalse(any("duration" in column for column in CSV_COLUMNS))
        self.assertEqual(list(self.folder.iterdir()), [self.path])

    def test_creation_counts_are_not_net_deltas_or_property_updates(self):
        names = ["create_node", "create_relationship", "create_relationship",
                 "delete_node", "delete_relationship", "delete_relationship",
                 "set_node_property", "set_relationship_property"]
        self.proposal["operations"] = [{"operation": name, "reason": "Coherent change"}
                                       for name in names]
        self.responses(self.proposal, self.judgment)

        def apply(proposal):
            self.apply_candidate(proposal)
            return tuple(AppliedOperation(index, name, 1) for index, name in enumerate(names))

        self.apply.side_effect = apply
        self.run_loop()
        for row in self.rows():
            expected = ("1", "2") if row["row_type"] in {"proposal", "proposal_apply", "transfer"} else ("", "")
            self.assertEqual((row["proposed_node_count"], row["proposed_relationship_count"]), expected)
        self.assertEqual(self.rows("transfer")[0]["node_count_delta"], "0")
        self.assertEqual(self.rows("transfer")[0]["relationship_count_delta"], "0")
        self.assertEqual(self.repository.get_graph_snapshot.call_count, 5)

    def test_creation_counts_show_proposal_but_zero_after_rollback(self):
        self.proposal["operations"] = [{"operation": "create_node"}, {"operation": "create_relationship"}]
        self.responses(self.proposal)
        self.apply.side_effect = ProposalValidationError("Last operation failed; whole batch rolled back")
        self.run_loop()
        proposed = self.rows("proposal")[0]
        applied = self.rows("proposal_apply")[0]
        self.assertEqual((proposed["proposed_node_count"], proposed["proposed_relationship_count"]), ("1", "1"))
        self.assertEqual((applied["proposed_node_count"], applied["proposed_relationship_count"]), ("0", "0"))
        self.assertEqual(self.rows("transfer"), [])

    def test_creation_counts_are_zero_when_transfer_fails(self):
        self.proposal["operations"] = [{"operation": "create_node"}, {"operation": "create_relationship"}]
        self.responses(self.proposal, self.judgment)

        def apply(proposal):
            self.apply_candidate(proposal)
            return (AppliedOperation(0, "create_node", 1), AppliedOperation(1, "create_relationship", 1))

        self.apply.side_effect = apply
        self.promote.side_effect = RuntimeError("Transfer failed")
        with self.assertRaisesRegex(RuntimeError, "Transfer failed"):
            self.run_loop()
        applied = self.rows("proposal_apply")[0]
        transferred = self.rows("transfer")[0]
        self.assertEqual((applied["proposed_node_count"], applied["proposed_relationship_count"]), ("1", "1"))
        self.assertEqual((transferred["proposed_node_count"], transferred["proposed_relationship_count"]), ("0", "0"))

    def test_trial_creation_is_logged_before_validation_even_if_rules_reject_it(self):
        self.proposal["operations"] = [{"operation": "create_node"}, {"operation": "create_relationship"}]
        self.responses(self.proposal)

        def apply(proposal):
            self.apply_candidate(proposal)
            return (AppliedOperation(0, "create_node", 1), AppliedOperation(1, "create_relationship", 1))

        def validate(*args, **kwargs):
            row = self.rows("proposal_apply")[0]
            self.assertEqual((row["proposed_node_count"], row["proposed_relationship_count"]), ("1", "1"))
            return [{"graph_id": "story_temp", "entity_id": "new_node",
                     "detail": "Missing temporal support"}], None, None

        self.apply.side_effect = apply
        self.driver.execute_query.side_effect = validate
        self.run_loop()
        self.assertEqual(self.rows("node_iteration")[-1]["node_iteration_status"], "rejected_structure")
        self.assertEqual(self.rows("transfer"), [])
        self.delete.assert_called_once()

    def test_each_operation_is_on_disk_before_the_next_operation_starts(self):
        checkpoints = []

        def checkpoint(expected):
            rows = self.rows()
            self.assertEqual([row["row_type"] for row in rows], expected)
            checkpoints.append(self.path.read_bytes())

        def create():
            checkpoint(["run", "node_iteration", "proposal"])
            self.create_temp()

        def apply(proposal):
            checkpoint(["run", "node_iteration", "proposal", "temporary_graph"])
            return self.apply_candidate(proposal)

        def query(*args, **kwargs):
            count = len(self.rows("validation_query"))
            checkpoint(["run", "node_iteration", "proposal", "temporary_graph",
                        "proposal_apply"] + ["validation_query"] * count)
            return [], None, None

        def call_llm(prompt):
            if "proposal" not in [row["row_type"] for row in self.rows()]:
                checkpoint(["run", "node_iteration"])
                return SimpleNamespace(final_response=json.dumps(self.proposal))
            checkpoint(["run", "node_iteration", "proposal", "temporary_graph",
                        "proposal_apply"] + ["validation_query"] * 3)
            return SimpleNamespace(final_response=json.dumps(self.judgment))

        def promote(**kwargs):
            self.assertEqual(self.rows()[-1]["row_type"], "judge")
            checkpoints.append(self.path.read_bytes())
            return GraphPromotionResult("story", "story_temp", 1, 0)

        self.create.side_effect, self.apply.side_effect = create, apply
        self.driver.execute_query.side_effect = query
        self.thread.run.side_effect, self.promote.side_effect = call_llm, promote
        self.run_loop()
        final_bytes = self.path.read_bytes()
        for previous_bytes in checkpoints:
            self.assertTrue(final_bytes.startswith(previous_bytes))

    def test_transfer_counts_are_written_before_target_refresh_without_extra_reads(self):
        self.promote.return_value = GraphPromotionResult(
            "story", "story_temp", 3, 2, source_node_count=1, source_relationship_count=4,
        )
        original_discovery = self.repository.get_target_nodes.return_value

        def discover(*args):
            if self.promote.called:
                transfer = self.rows("transfer")[0]
                self.assertEqual(transfer["node_count_delta"], "2")
                self.assertEqual(transfer["relationship_count_delta"], "-2")
                self.assertEqual(transfer["source_relationship_count"], "4")
                self.assertEqual(transfer["temporary_relationship_count"], "2")
                self.assertEqual(self.rows("run")[-1]["run_status"], "running")
            return original_discovery

        self.repository.get_target_nodes.side_effect = discover
        self.run_loop()
        # Snapshot calls belong to existing guards and judge preparation, not logging.
        self.assertEqual(self.repository.get_graph_snapshot.call_count, 5)
        self.promote.assert_called_once()

    def test_every_judge_attempt_has_its_own_prompt_counts_and_result(self):
        # A syntactically valid JSON value with the wrong shape is a failed attempt too.
        self.responses(self.proposal, RuntimeError("No response"), [], self.judgment)
        self.run_loop(evaluation_retries=2)
        judges = self.rows("judge")
        self.assertEqual([r["judge_attempt_count"] for r in judges], ["1", "2", "3"])
        self.assertEqual([r["judge_status"] for r in judges], ["error", "error", "evaluated"])
        self.assertIn("No response", judges[0]["error_message"])
        self.assertIn("invalid fields", judges[1]["error_message"])
        self.assertEqual(judges[2]["error_message"], "")
        for failed in judges[:2]:
            self.assertEqual(failed["motivational_depth_before_score"], "")
            self.assertEqual(failed["judge_verdict"], "")
        llm_rows = [row for row in self.rows() if row["row_type"] in ("proposal", "judge")]
        self.assertEqual(len(llm_rows), self.thread.run.call_count)
        for row, call in zip(llm_rows, self.thread.run.call_args_list):
            prompt = call.args[0]
            self.assertEqual(int(row["prompt_word_count"]), len(prompt.split()))
            self.assertEqual(int(row["prompt_char_count"]), len(prompt))
            self.assertTrue(row["started_at_utc"])
            self.assertTrue(row["ended_at_utc"])
        self.assertEqual(len(self.rows("validation_query")), 3)
        self.assertEqual(len(self.rows("proposal")), 1)
        self.apply.assert_called_once()
        error_log = self.error_log_text()
        self.assertEqual(error_log.count("stage=judge"), 2)
        self.assertIn("RuntimeError: No response", error_log)
        self.assertIn("ValueError: Literary judgment has invalid fields", error_log)

    def test_retry_is_saved_before_the_next_llm_call(self):
        def call_llm(prompt):
            judges = self.rows("judge")
            if not self.rows("proposal"):
                return SimpleNamespace(final_response=json.dumps(self.proposal))
            if not judges:
                raise RuntimeError("Retry me")
            self.assertIn("RuntimeError: Retry me", self.error_log_text())
            self.assertEqual(judges[0]["judge_status"], "error")
            self.assertIn("Retry me", judges[0]["error_message"])
            return SimpleNamespace(final_response=json.dumps(self.judgment))

        self.thread.run.side_effect = call_llm
        self.run_loop()
        self.assertEqual(len(self.rows("judge")), 2)

    def test_judge_exhaustion_keeps_each_failure_without_scores_or_transfer(self):
        self.responses(self.proposal, ValueError("invalid response"), ValueError("invalid response"))
        self.run_loop()
        self.assertEqual(len(self.rows("judge")), 2)
        for row in self.rows("judge"):
            self.assertEqual(row["judge_status"], "error")
            self.assertEqual(row["judge_verdict"], "")
            self.assertEqual(row["motivational_depth_after_score"], "")
        self.assertEqual(self.rows("transfer"), [])
        self.assertEqual(self.rows("node_iteration")[-1]["node_iteration_status"], "evaluation_error")

    def test_violations_are_saved_and_do_not_stop_other_queries(self):
        violation = {"graph_id": "story_temp", "detail": 'Missing "writer",\ncheck L1'}
        self.driver.execute_query.side_effect = [([violation, violation], None, None),
                                               ([], None, None), ([], None, None)]
        self.run_loop()
        rows = self.rows("validation_query")
        self.assertEqual([row["query_status"] for row in rows], ["failed", "success", "success"])
        self.assertEqual(rows[0]["violation_Query_count"], "2")
        self.assertEqual(json.loads(rows[0]["violation_summary"]), [violation, violation])
        self.assertTrue(all(row["ended_at_utc"] == "" for row in rows))
        self.assertEqual(self.rows("judge"), [])
        self.promote.assert_not_called()
        self.delete.assert_called_once()

    def test_query_exception_preserves_previous_result_and_current_error(self):
        self.driver.execute_query.side_effect = [([], None, None), RuntimeError("Database unavailable")]
        with self.assertRaisesRegex(RuntimeError, "Database unavailable"):
            self.run_loop()
        rows = self.rows("validation_query")
        self.assertEqual([r["query_status"] for r in rows], ["success", "error"])
        self.assertEqual(rows[1]["violation_Query_count"], "")
        self.assertIn("Database unavailable", rows[1]["error_message"])
        self.assertEqual(self.rows()[-1]["run_status"], "execution_error")

    def test_transfer_failure_has_its_own_record(self):
        self.promote.side_effect = RuntimeError("Source changed")
        with self.assertRaisesRegex(RuntimeError, "Source changed"):
            self.run_loop()
        row = self.rows("transfer")[0]
        self.assertEqual(row["transfer_status"], "error")
        self.assertIn("Source changed", row["error_message"])
        self.assertEqual(row["judge_status"], "")
        self.assertEqual(self.rows("judge")[0]["judge_status"], "evaluated")
        error_log = self.error_log_text()
        self.assertIn("Traceback (most recent call last)", error_log)
        self.assertIn("RuntimeError: Source changed", error_log)
        self.assertIn("target_node_id=L1", error_log)
        self.assertEqual(error_log.count("stage=step"), 1)
        self.assertNotIn("stage=loop", error_log)

    def test_early_exits_do_not_create_rows_for_operations_that_never_ran(self):
        self.responses({"graph_id": "story", "target_node_id": "L1", "round_number": 1, "operations": []})
        self.run_loop()
        self.assertEqual([r["row_type"] for r in self.rows()],
                         ["run", "node_iteration", "proposal", "node_iteration", "run"])
        self.assertEqual(self.rows("proposal")[0]["candidate_operation_count"], "0")
        self.assertEqual(self.rows("proposal")[0]["proposed_node_count"], "0")
        self.assertEqual(self.rows("proposal")[0]["proposed_relationship_count"], "0")
        self.assertEqual(self.rows("node_iteration")[-1]["node_iteration_status"], "no_proposal")
        self.create.assert_not_called()

    def test_rollback_has_zero_committed_operations(self):
        self.apply.side_effect = ProposalValidationError("Invalid operation")
        self.delete.side_effect = lambda: self.assertIn(
            "ProposalValidationError: Invalid operation", self.error_log_text(),
        )
        self.run_loop()
        row = self.rows("proposal_apply")[0]
        self.assertEqual(row["proposal_apply_status"], "error")
        self.assertEqual(row["graph_operation_count"], "0")
        self.assertEqual(self.rows("validation_query"), [])
        self.delete.assert_called_once()
        self.assertIn("stage=proposal_apply", self.error_log_text())

    def error_log_text(self):
        files = list(self.folder.glob("exception_log_*.txt"))
        self.assertEqual(len(files), 1)
        self.assertRegex(files[0].name, r"^exception_log_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}-\d{6}\.txt$")
        return files[0].read_text(encoding="utf-8")

    def test_loop_setup_exception_is_logged_before_any_csv_or_mutation(self):
        self.repository.get_target_nodes.side_effect = RuntimeError("Discovery failed")
        with self.assertRaisesRegex(RuntimeError, "Discovery failed"):
            self.run_loop()
        self.assertIn("RuntimeError: Discovery failed", self.error_log_text())
        self.assertFalse(self.path.exists())
        self.create.assert_not_called()

    def test_unexpected_step_exception_is_saved_before_cleanup_and_not_duplicated(self):
        self.apply.side_effect = RuntimeError("Unexpected apply failure")
        self.delete.side_effect = lambda: self.assertIn(
            "RuntimeError: Unexpected apply failure", self.error_log_text(),
        )
        with self.assertRaisesRegex(RuntimeError, "Unexpected apply failure"):
            self.run_loop()
        self.assertEqual(self.error_log_text().count("stage=step"), 1)
        self.assertNotIn("stage=loop", self.error_log_text())

    def test_exception_log_failure_does_not_replace_processing_error(self):
        log = LoopExceptionLog(self.folder, "example", "story")
        error = RuntimeError("Original failure")
        with patch.object(Path, "open", side_effect=OSError("Disk full")):
            log.write(error, stage="loop")
        self.assertIn("Disk full", error.__notes__[0])

    def test_proposer_error_records_prompt_counts_and_original_error(self):
        message = 'Proposer failed, "network"\nerror'
        self.responses(RuntimeError(message))
        with self.assertRaisesRegex(RuntimeError, "Proposer failed"):
            self.run_loop()
        row = self.rows("proposal")[0]
        self.assertEqual(row["proposer_status"], "error")
        self.assertEqual(row["proposed_node_count"], "")
        self.assertEqual(row["proposed_relationship_count"], "")
        self.assertEqual(row["error_message"], f"RuntimeError: {message}")
        self.assertEqual(int(row["prompt_char_count"]), len(self.thread.run.call_args.args[0]))
        self.assertEqual(self.thread.run.call_count, 1)
        self.assertEqual(self.rows("validation_query"), [])

    def test_each_candidate_call_is_logged_even_when_the_caller_retries(self):
        self.responses(RuntimeError("First attempt failed"), self.proposal)
        log = ImprovementCSVLog(self.path, "example", "story")
        self.addCleanup(log.close)
        args = dict(repository=self.repository, thread=self.thread, schema_contract="قرارداد\n text",
                    target_node_id="L1", round_number=1, log_event=log.write)
        with self.assertRaisesRegex(RuntimeError, "First attempt failed"):
            run_node_improvement(**args)
        self.assertEqual(len(self.rows("proposal")), 1)
        run_node_improvement(**args)
        self.assertEqual([r["proposer_status"] for r in self.rows("proposal")], ["error", "success"])

    def test_temporary_graph_failure_is_written_before_run_failure(self):
        self.create.side_effect = RuntimeError("Copy failed")
        with self.assertRaisesRegex(RuntimeError, "Copy failed"):
            self.run_loop()
        row = self.rows("temporary_graph")[0]
        self.assertEqual(row["temp_graph_create_status"], "error")
        self.assertIn("Copy failed", row["error_message"])
        self.assertEqual(self.rows("proposal_apply"), [])

    def test_default_output_is_one_csv_in_outputs(self):
        self.responses({"graph_id": "story", "target_node_id": "L1", "round_number": 1, "operations": []})
        with patch("literary_graph_evaluation.PROJECT_ROOT", self.folder):
            report = run_improvement_loop(repository=self.repository, target_node_ids=("L1",), max_rounds=1)
        output = Path(report["output_path"])
        self.assertEqual(output.parent, self.folder / "outputs")
        self.assertEqual(output.suffix, ".csv")
        self.assertEqual(list(output.parent.iterdir()), [output])

    def test_archive_path_is_rejected_before_writing(self):
        with self.assertRaisesRegex(ValueError, "read-only archive"):
            run_improvement_loop(repository=self.repository,
                output_path=Path(__file__).resolve().parents[1] / "test_outputs" / "never-create.csv")

    def test_csv_round_trip_preserves_quotes_multiline_and_blank_columns(self):
        log = ImprovementCSVLog(self.path, "example", "story")
        self.addCleanup(log.close)
        message = 'Error, "quoted"\r\nnext\tline'
        log.write("judge", error_message=message, judge_attempt_count=1)
        row = self.rows()[0]
        self.assertEqual(row["error_message"], message)
        self.assertEqual(row["query_id"], "")
        self.assertEqual(row["prompt_char_count"], "")
        self.assertTrue(self.path.read_bytes().startswith(b"\xef\xbb\xbf"))

    def test_logging_failure_preserves_previous_records_and_processing_exception(self):
        log = ImprovementCSVLog(self.path, "example", "story")
        self.addCleanup(log.close)
        log.write("run", run_status="running")
        previous = self.path.read_bytes()
        with patch.object(log.writer, "writerow", side_effect=OSError("Disk full")):
            with self.assertRaisesRegex(OSError, "Disk full"):
                log.write("judge", judge_status="evaluated")
            try:
                raise RuntimeError("Original processing error")
            except RuntimeError as exc:
                log.write("judge", judge_status="error")
                self.assertIn("Disk full", exc.__notes__[0])
        self.assertEqual(self.path.read_bytes(), previous)
