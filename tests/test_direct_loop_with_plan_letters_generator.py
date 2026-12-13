"""Verify two-stage generation using the real SDK and an in-memory HTTP transport."""

from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

import httpx
from openai import OpenAI as SDKClient

import direct_loop_with_plan_letters_generator as generator
from narrative_planning_contract import build_shared_story_brief, letter_role_assignments
from story_skeleton_generator import StorySkeletonGenerator


def example_plan(count):
    contract = generator._textual_contract()

    def record(kind, identifier, **overrides):
        result = {}
        for name, spec in contract[kind].items():
            if not spec["mandatory"]:
                continue
            value_type = spec["types"][0]
            result[name] = ([] if value_type.startswith("LIST") else
                            False if value_type.startswith("BOOLEAN") else
                            1 if value_type.startswith("INTEGER") else "Recorded narrative detail")
        result.update(id=identifier, **overrides)
        return result

    plan = {
        "global_plan": "Two correspondents uncover a falsified logbook and decide to protect the harbor.",
        "characters": [record("Character", "C1"), record("Character", "C2")],
        "narrators": [record("Narrator", "N1", character_id="C1"),
                      record("Narrator", "N2", character_id="C2")],
        "timepoints": [record("TimePoint", f"T{number}") for number in range(1, count + 1)],
        "places": [record("Place", "P1")],
        "narrative_goals": [record("NarrativeGoal", "G1", owners=["C1", "C2"], scope="global")],
        "emotions": [record("Emotion", "E1")], "letters": [], "support": {},
    }
    for role in letter_role_assignments(count):
        properties = {key: value for key, value in role.items() if key != "id"}
        plan["letters"].append(record(
            "Letter", role["id"], **properties, place_id="P1", goal_id="G1", emotion_id="E1",
            description=f"LETTER_PLAN_DETAIL_{role['number']:03d}",
        ))
    return plan


def response_payload(text):
    return {"id": "resp_mock", "object": "response", "created_at": 1,
            "status": "completed", "model": "test-model", "output": [
                {"type": "message", "id": "msg_mock", "role": "assistant", "status": "completed",
                 "content": [{"type": "output_text", "text": text, "annotations": []}]},
            ]}


class TestDirectLoopWithPlan(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config_path = self.root / "config.json"
        self.config = {"letter_count": 12, "model": "test-model", "reasoning_effort": "low",
                       "openai": {"name": "test", "api_key": "test-secret", "max_retries": 0}}
        self.save_config()
        self.requests = []
        self.reply = self.default_reply
        self.addCleanup(patch.stopall)
        patch.object(generator.truststore, "inject_into_ssl").start()

        def factory(**settings):
            def handle(request):
                payload = json.loads(request.content)
                self.requests.append(payload)
                reply = self.reply(payload)
                return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=response_payload(reply))
            return SDKClient(**settings, http_client=httpx.Client(transport=httpx.MockTransport(handle)))

        patch.object(generator, "OpenAI", side_effect=factory).start()

    def save_config(self):
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")

    def default_reply(self, payload):
        if payload["text"]["format"]["type"] == "json_object":
            return json.dumps(example_plan(self.config["letter_count"]))
        number = sum(request["text"]["format"]["type"] == "text" for request in self.requests)
        return f"Dear friend,\nUNIQUE_GENERATED_PROSE_{number:03d}\nYours, the keeper"

    def create(self):
        return generator.create_plan(story_topic="A falsified harbor logbook",
                                     story_overview="Correspondence reveals a betrayal.",
                                     config_path=self.config_path, output_dir=self.root / "outputs")

    def generate(self, path):
        return generator.generate_letters_from_plan(path, config_path=self.config_path)

    def test_two_stages_use_config_count_same_folder_and_no_prose_history(self):
        path = self.create()
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(path.name, "plan.txt")
        self.assertEqual({entry.name for entry in path.parent.iterdir()}, {"plan.txt"})
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), example_plan(12))
        self.assertRegex(path.parent.name,
                         r"^direct_loop_with_plan_letters_generator_\d{4}-\d{2}-\d{2}_[A-Za-z]+_\d{2}-\d{2}-\d{2}$")
        letters = self.generate(path)
        self.assertEqual(len(letters), 1)
        self.assertEqual(len(self.requests), 13)
        self.assertEqual(letters[0], path.parent / "text_plan_letters.txt")
        expected = "\n-------------------------------------------------------------------------\n".join(
            f"Dear friend,\nUNIQUE_GENERATED_PROSE_{number:03d}\nYours, the keeper"
            for number in range(1, 13)) + "\n"
        self.assertEqual(letters[0].read_text(encoding="utf-8"), expected)
        self.assertEqual({entry.name for entry in path.parent.iterdir()},
                         {"plan.txt", *(letter.name for letter in letters)})
        for request in self.requests:
            self.assertIsInstance(request["input"], str)
            self.assertNotIn("previous_response_id", request)
            self.assertNotIn("conversation", request)
            self.assertFalse(request["store"])
            self.assertNotIn("UNIQUE_GENERATED_PROSE_", request["input"])
        second_prompt = self.requests[2]["input"]
        self.assertIn("LETTER_PLAN_DETAIL_002", second_prompt)
        self.assertIn("LETTER_PLAN_DETAIL_001", second_prompt)
        self.assertNotIn("LETTER_PLAN_DETAIL_012", second_prompt)
        self.assertIn("protect the harbor", second_prompt)
        for output in path.parent.iterdir():
            self.assertNotIn("test-secret", output.read_text(encoding="utf-8"))

    def test_resume_uses_saved_count_and_never_reads_prior_letter_prose(self):
        self.config["letter_count"] = 3
        self.save_config()
        path = self.create()
        letters = self.generate(path)
        original_second_prompt = self.requests[2]["input"]
        letters[0].write_text("MODIFIED_PREVIOUS_LETTER_MUST_NOT_BE_READ\n", encoding="utf-8")
        self.config["letter_count"] = 100
        self.save_config()
        resumed = self.generate(path.parent)
        self.assertEqual(len(resumed), 1)
        self.assertEqual(len(self.requests), 6)
        self.assertEqual(self.requests[-2]["input"], original_second_prompt)
        for request in self.requests[-2:]:
            self.assertNotIn("MODIFIED_PREVIOUS_LETTER", request["input"])
        self.generate(path)
        self.assertEqual(len(self.requests), 6)

    def test_shared_brief_roles_and_attribute_optionality_match_graph_planning(self):
        topic, overview = "A falsified logbook", "Letters reveal a betrayal."
        text_prompt = generator.build_plan_prompt(topic, overview, 12)
        graph_prompt = StorySkeletonGenerator(graph_id="comparison").build_skeleton_prompt(
            story_topic=topic, story_overview=overview, letter_count=12)
        shared = build_shared_story_brief(topic, overview, 12)
        self.assertIn(shared, text_prompt)
        self.assertIn(shared, graph_prompt)
        contract = generator._textual_contract()
        self.assertTrue(contract["Character"]["writing_style_vocabulary"]["mandatory"])
        self.assertTrue(contract["Character"]["writing_style_sentence_pattern"]["mandatory"])
        self.assertFalse(contract["Character"]["writing_style_sensory_focus"]["mandatory"])
        self.assertTrue(contract["Letter"]["tone"]["mandatory"])
        self.assertFalse(contract["Letter"]["knowledge_before"]["mandatory"])
        self.assertNotIn("tone_and_voice", contract["Letter"])

    def test_structural_repair_is_bounded_without_extra_files(self):
        self.config["letter_count"] = 2
        self.save_config()
        self.reply = lambda payload: "{}" if len(self.requests) == 1 else json.dumps(example_plan(2))
        path = self.create()
        self.assertEqual(len(self.requests), 2)
        self.assertEqual({entry.name for entry in path.parent.iterdir()}, {"plan.txt"})
        self.assertIn("STRUCTURAL VALIDATION FAILURE", self.requests[-1]["input"])

    def test_invalid_plan_never_starts_letter_generation(self):
        self.reply = lambda payload: "{}"
        with self.assertRaisesRegex(ValueError, "one structural repair"):
            self.create()
        self.assertEqual(len(self.requests), 2)
        self.assertFalse((self.root / "outputs").exists())

    def test_invalid_roles_missing_fields_and_references_are_rejected(self):
        contract = generator._textual_contract()
        plan = example_plan(3)
        generator.validate_plan(plan, 3, contract)
        mutations = [
            lambda p: p["letters"].pop(),
            lambda p: p["letters"][1].update(writer_id="C1"),
            lambda p: p["letters"][0].pop("tone"),
            lambda p: p["letters"][0].update(goal_id="missing"),
            lambda p: p["characters"][1].update(id="C1"),
            lambda p: p["letters"][0].update(tone_and_voice="Extra detail"),
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                invalid = deepcopy(plan)
                mutation(invalid)
                with self.assertRaises(ValueError):
                    generator.validate_plan(invalid, 3, contract)

    def test_plan_file_is_sufficient_and_invalid_plan_is_rejected_before_a_request(self):
        self.config["letter_count"] = 2
        self.save_config()
        path = self.create()
        standalone = self.root / "standalone"
        standalone.mkdir()
        copied_plan = standalone / "plan.txt"
        copied_plan.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        self.assertEqual(len(self.generate(copied_plan)), 1)
        invalid = json.loads(copied_plan.read_text(encoding="utf-8"))
        invalid["letters"][0]["goal_id"] = "missing"
        copied_plan.write_text(json.dumps(invalid), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unresolved NarrativeGoal"):
            self.generate(copied_plan)
        self.assertEqual(len(self.requests), 3)

    def test_failed_letter_creates_no_extra_files_and_resume_is_possible(self):
        self.config["letter_count"] = 3
        self.save_config()
        path = self.create()

        def fail_second(payload):
            if len(self.requests) == 3:
                return httpx.Response(500, json={"error": {"message": "test-secret"}})
            return self.default_reply(payload)

        self.reply = fail_second
        with self.assertRaisesRegex(generator.ModelAPIError, r"\[2\]") as caught:
            self.generate(path)
        output = path.parent / "text_plan_letters.txt"
        first_letter = output.read_text(encoding="utf-8")
        self.assertNotIn("-------------------------------------------------------------------------", first_letter)
        self.assertNotIn("test-secret", str(caught.exception))
        self.assertEqual({entry.name for entry in path.parent.iterdir()},
                         {"plan.txt", "text_plan_letters.txt"})
        self.reply = self.default_reply
        self.assertEqual(self.generate(path), [output])
        self.assertEqual(len(self.requests), 5)
        self.assertTrue(output.read_text(encoding="utf-8").startswith(first_letter))
        self.assertEqual(output.read_text(encoding="utf-8").count(
            "\n-------------------------------------------------------------------------\n"), 2)

    def test_invalid_count_and_archive_output_are_rejected_without_api_calls(self):
        for count in (0, -1, True, "12"):
            self.config["letter_count"] = count
            self.save_config()
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.create()
        self.config["letter_count"] = 3
        self.save_config()
        with self.assertRaisesRegex(ValueError, "read-only archive"):
            generator.create_plan(story_topic="Topic", story_overview="Overview",
                                  config_path=self.config_path,
                                  output_dir=generator.PROJECT_ROOT / "test_outputs" / "forbidden_run")
        self.assertEqual(self.requests, [])

    def test_empty_or_incomplete_letter_response_is_not_published(self):
        self.config["letter_count"] = 1
        self.save_config()
        for status, text in (("completed", ""), ("incomplete", "An unfinished letter")):
            with self.subTest(status=status):
                self.reply = self.default_reply
                path = self.create()
                payload = response_payload(text)
                payload["status"] = status
                self.reply = lambda request: httpx.Response(200, json=payload)
                with self.assertRaises(generator.ModelAPIError):
                    self.generate(path)
                self.assertFalse((path.parent / "text_plan_letters.txt").exists())
                self.assertEqual({entry.name for entry in path.parent.iterdir()}, {"plan.txt"})

    def test_same_second_runs_get_separate_folders(self):
        instant = datetime(2026, 11, 30, 14, 5, 9, tzinfo=ZoneInfo("America/New_York"))
        with patch.object(generator, "datetime") as clock:
            clock.now.return_value = instant
            first = self.create()
            second = self.create()
        self.assertNotEqual(first.parent, second.parent)
        self.assertIn("2026-11-30_Monday_14-05-09", first.parent.name)
        self.assertTrue(second.parent.name.endswith("_01"))


if __name__ == "__main__":
    unittest.main()
