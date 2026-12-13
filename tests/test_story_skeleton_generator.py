"""Tests for prompt building, the real OpenAI API, and full graph creation."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from narrative_graph_improver import (
    Neo4jConfig,
    PROJECT_ROOT,
    ValidationReport,
    ValidationRuleResult,
)
from story_skeleton_generator import (
    SkeletonRuleViolationError,
    StorySkeletonGenerator,
    main,
)


class TestStorySkeletonGenerator(unittest.TestCase):
    def test_cli_reads_overview_and_uses_configured_letter_count(self) -> None:
        with TemporaryDirectory() as folder:
            overview_path = Path(folder) / "overview.txt"
            overview = "Two archivists exchange letters.\nA missing record exposes a betrayal.\n"
            overview_path.write_text(overview, encoding="utf-8")
            with (
                patch("story_skeleton_generator.Neo4jConfig.from_json",
                      return_value=SimpleNamespace(graph_id="cli_story", letter_count=12)),
                patch.object(StorySkeletonGenerator, "from_config") as factory,
                patch("builtins.print"),
            ):
                self.assertEqual(main([
                    "--topic", "A missing archive record",
                    "--overview-file", str(overview_path),
                ]), 0)

            generator = factory.return_value.__enter__.return_value
            arguments = generator.create_story_skeleton.call_args.kwargs
            self.assertEqual(arguments["story_topic"], "A missing archive record")
            self.assertEqual(arguments["story_overview"], overview)
            self.assertEqual(arguments["letter_count"], 12)
            self.assertEqual(arguments["llm_output_path"].parent, PROJECT_ROOT / "outputs")
            self.assertTrue(arguments["llm_output_path"].name.startswith("cli_story_story_skeleton_"))

    def test_cli_missing_overview_never_connects_to_database(self) -> None:
        with TemporaryDirectory() as folder, patch.object(
            StorySkeletonGenerator, "from_config"
        ) as factory:
            with self.assertRaises(FileNotFoundError):
                main(["--topic", "An archive mystery", "--overview-file",
                      str(Path(folder) / "missing.txt")])
            factory.assert_not_called()

    @staticmethod
    def configured_graph_id() -> str:
        return Neo4jConfig.from_json().graph_id

    def test_build_skeleton_prompt(self) -> None:
        graph_id = self.configured_graph_id()
        generator = StorySkeletonGenerator(graph_id=graph_id)

        prompt = generator.build_skeleton_prompt(
            story_topic="A lighthouse keeper discovers a falsified logbook.",
            story_overview=(
                "Three letters reveal a warning, a concealed betrayal, and a "
                "final choice to keep the harbor light burning."
            ),
        )

        self.assertIn(json.dumps(graph_id), prompt)
        self.assertIn("A lighthouse keeper discovers", prompt)
        self.assertIn("Return exactly 3 Letter nodes", prompt)
        self.assertIn("AUTHORITATIVE DB SCHEMA", prompt)
        self.assertIn("AUTHORITATIVE VALIDATION RULE SUMMARIES", prompt)
        self.assertIn('"id": "HR-01"', prompt)
        self.assertIn('"id": "WR-10"', prompt)
        self.assertNotIn('"cypher_query"', prompt)
        self.assertNotIn("MATCH (reply:Letter)", prompt)
        self.assertNotIn("Cypher query", prompt)
        self.assertNotIn("Return between 28 and 32 total nodes", prompt)
        self.assertNotIn("at most 4 supporting nodes", prompt)
        self.assertNotIn("no more than 2 of them", prompt)
        self.assertIn("There is no minimum or maximum", prompt)
        self.assertIn(
            "L1: writer=C1, receiver=C2, narrator=N1, time=T1, act=1",
            prompt,
        )
        self.assertIn(
            "L2: writer=C2, receiver=C1, narrator=N2, time=T2, act=2",
            prompt,
        )
        self.assertIn('"act": 1', prompt)
        self.assertNotIn("validation_summary", prompt)
        self.assertIn("L2 RESPONDS_TO L1", prompt)
        self.assertIn("L3 RESPONDS_TO L2", prompt)
        self.assertNotIn("L4 RESPONDS_TO L3", prompt)
        self.assertIn("T1 BEFORE T2", prompt)
        self.assertIn("T2 BEFORE T3", prompt)
        self.assertNotIn("T3 BEFORE T4", prompt)
        self.assertIn("Set N1.character_id to C1", prompt)
        self.assertIn("Return one JSON object only", prompt)

    def test_build_twelve_letter_skeleton_prompt(self) -> None:
        generator = StorySkeletonGenerator(graph_id="twelve_letter_story")
        prompt = generator.build_skeleton_prompt(
            story_topic="A lighthouse keeper discovers a falsified logbook.",
            story_overview="Twelve letters uncover a betrayal and save a fleet.",
            letter_count=12,
        )
        self.assertIn("Return exactly 12 Letter nodes", prompt)
        for number in range(1, 13):
            writer, receiver, narrator = (
                ("C1", "C2", "N1") if number % 2 else ("C2", "C1", "N2")
            )
            act = 1 if number <= 4 else 2 if number <= 9 else 3
            self.assertIn(
                f"L{number}: writer={writer}, receiver={receiver}, "
                f"narrator={narrator}, time=T{number}, act={act}",
                prompt,
            )
            if number > 1:
                self.assertIn(f"L{number} RESPONDS_TO L{number - 1}", prompt)
                self.assertIn(f"T{number - 1} BEFORE T{number}", prompt)
        self.assertNotIn("L13:", prompt)
        self.assertNotIn("T12 BEFORE T13", prompt)
        for invalid in (0, -1, True, 1.5, "12"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                generator.build_skeleton_prompt(
                    story_topic="Topic", story_overview="Overview",
                    letter_count=invalid,
                )

    def test_create_story_skeleton_repairs_invalid_json_in_same_thread(
        self,
    ) -> None:
        graph_id = self.configured_graph_id()
        generator = StorySkeletonGenerator(
            graph_id=graph_id,
            driver=object(),
            database="neo4j",
        )
        payload = {
            "graph_id": graph_id,
            "nodes": [],
            "relationships": [],
        }
        report = ValidationReport(graph_id=graph_id, results=())

        class FakeThread:
            def __init__(self) -> None:
                self.prompts: list[str] = []
                self.responses = iter(
                    (
                        '{"graph_id":',
                        json.dumps(payload),
                    )
                )

            def run(self, prompt: str) -> SimpleNamespace:
                self.prompts.append(prompt)
                return SimpleNamespace(final_response=next(self.responses))

        thread = FakeThread()
        context_entries = []

        @contextmanager
        def fake_thread_context():
            context_entries.append(thread)
            yield thread

        with TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "attempts.json"
            with (
                patch(
                    "story_skeleton_generator.openai_session",
                    fake_thread_context,
                ),
                patch.object(generator, "graph_exists", return_value=False),
                patch.object(
                    generator,
                    "build_skeleton_prompt",
                    return_value="initial prompt",
                ),
                patch.object(generator, "validate_graph_payload"),
                patch.object(
                    generator,
                    "create_graph_in_transaction",
                    return_value=report,
                ),
            ):
                result = generator.create_story_skeleton(
                    story_topic="Topic",
                    story_overview="Overview",
                    letter_count=2,
                    llm_output_path=output_path,
                )

            log = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(context_entries, [thread])
        self.assertEqual(len(thread.prompts), 2)
        self.assertEqual(thread.prompts[0], "initial prompt")
        self.assertIn("invalid_skeleton_payload", thread.prompts[1])
        self.assertIn('"position": 12', thread.prompts[1])
        self.assertEqual(
            [item["status"] for item in result.attempts],
            ["failed", "succeeded"],
        )
        self.assertEqual(log["final_status"], "succeeded")
        self.assertEqual(log["attempt_count"], 2)
        self.assertEqual(log["attempts"][0]["raw_response"], '{"graph_id":')

    def test_create_story_skeleton_logs_both_structural_failures(
        self,
    ) -> None:
        graph_id = self.configured_graph_id()
        generator = StorySkeletonGenerator(
            graph_id=graph_id,
            driver=object(),
            database="neo4j",
        )
        payload = {
            "graph_id": graph_id,
            "nodes": [],
            "relationships": [],
        }
        failed_report = ValidationReport(
            graph_id=graph_id,
            results=(
                ValidationRuleResult(
                    rule_id="WR-03",
                    rule_type="warning",
                    title="Subsequent narrative consequence of a Letter",
                    violations=(
                        {
                            "entity_id": "L2",
                            "detail": "Important letter has no consequence",
                        },
                    ),
                ),
            ),
        )

        class FakeThread:
            def __init__(self) -> None:
                self.prompts: list[str] = []

            def run(self, prompt: str) -> SimpleNamespace:
                self.prompts.append(prompt)
                return SimpleNamespace(final_response=json.dumps(payload))

        thread = FakeThread()

        @contextmanager
        def fake_thread_context():
            yield thread

        with TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "attempts.json"
            with (
                patch(
                    "story_skeleton_generator.openai_session",
                    fake_thread_context,
                ),
                patch.object(generator, "graph_exists", return_value=False),
                patch.object(
                    generator,
                    "build_skeleton_prompt",
                    return_value="initial prompt",
                ),
                patch.object(generator, "validate_graph_payload"),
                patch.object(
                    generator,
                    "create_graph_in_transaction",
                    side_effect=(
                        SkeletonRuleViolationError(failed_report),
                        SkeletonRuleViolationError(failed_report),
                    ),
                ),
            ):
                with self.assertRaises(SkeletonRuleViolationError):
                    generator.create_story_skeleton(
                        story_topic="Topic",
                        story_overview="Overview",
                        letter_count=2,
                        llm_output_path=output_path,
                    )

            log = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(len(thread.prompts), 2)
        self.assertIn("WR-03", thread.prompts[1])
        self.assertIn("L2", thread.prompts[1])
        self.assertEqual(log["final_status"], "failed")
        self.assertEqual(log["attempt_count"], 2)
        self.assertEqual(
            [item["status"] for item in log["attempts"]],
            ["failed", "failed"],
        )
        self.assertEqual(
            log["attempts"][0]["failure"]["failed_rules"][0]["rule_id"],
            "WR-03",
        )

    @unittest.skipUnless(
        os.getenv("RUN_STORY_SKELETON_API_INTEGRATION") == "1",
        "Set RUN_STORY_SKELETON_API_INTEGRATION=1 for a real OpenAI API call.",
    )
    def test_call_openai_api(self) -> None:
        generator = StorySkeletonGenerator(
            graph_id=self.configured_graph_id()
        )

        raw_response = generator.call_openai_api(
            'Return exactly this JSON object and nothing else: '
            '{"status":"ok","source":"openai-api"}'
        )
        parsed = json.loads(raw_response)

        self.assertEqual(parsed, {"status": "ok", "source": "openai-api"})

    @unittest.skipUnless(
        os.getenv("RUN_STORY_SKELETON_CREATE_INTEGRATION") == "1",
        "Set RUN_STORY_SKELETON_CREATE_INTEGRATION=1 for OpenAI and Neo4j.",
    )
    def test_create_story_skeleton(self) -> None:
        config = Neo4jConfig.from_json()
        graph_id = config.graph_id
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        llm_output_path = (
            Path(PROJECT_ROOT)
            / "outputs"
            / f"{graph_id}_story_skeleton_{timestamp}.json"
        )
        print(f"\nStory skeleton LLM output: {llm_output_path}")
        with StorySkeletonGenerator.from_config() as generator:
            result = generator.create_story_skeleton(
                story_topic=(
                    "A lighthouse keeper discovers a falsified logbook."
                ),
                story_overview=(
                    f"Across {config.letter_count} alternating letters, keeper Mara "
                    "and harbor master Elias investigate a falsified storm log. "
                    "The opening letters establish the warning and their strained "
                    "trust. The middle letters uncover evidence, conflicting "
                    "loyalties, and the growing danger to the fleet. The closing "
                    "letters coordinate keeping the lighthouse operating through "
                    "the storm and confirm the fleet's rescue. Each reply advances "
                    "the investigation or changes the rescue plan."
                ),
                letter_count=config.letter_count,
                llm_output_path=llm_output_path,
            )

            self.assertTrue(llm_output_path.is_file())
            self.assertEqual(result.graph_id, graph_id)
            self.assertEqual(
                sum(
                    "Letter" in node["labels"]
                    for node in result.graph_payload["nodes"]
                ),
                config.letter_count,
            )
            self.assertGreater(result.node_count, 0)
            self.assertGreater(result.relationship_count, 0)
            self.assertTrue(result.validation_report.passed)
            self.assertEqual(result.validation_report.rule_count, 25)
            self.assertTrue(generator.graph_exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
