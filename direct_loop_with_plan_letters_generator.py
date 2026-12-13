"""Plan once, then write independent letters from the saved textual plan.

Public entry points: create_plan(...) -> Path, generate_letters_from_plan(path) -> list[Path].
Run this file with --help for the equivalent two-stage command-line interface.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import truststore
from openai import APIError, APIStatusError, OpenAI

from letter_generator import read_saved_letters, save_letter, save_letters
from narrative_graph_improver import (
    DEFAULT_LETTER_COUNT, DEFAULT_SCHEMA_PATH, extract_schema_contract,
)
from narrative_planning_contract import (
    build_shared_story_brief, letter_narrative_constraints,
    letter_role_assignments, render_role_plan,
)
from openai_client import DEFAULT_CONFIG_PATH, ModelAPIError, OpenAIConfig


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
RUN_PREFIX = "direct_loop_with_plan_letters_generator"
RUN_TIMEZONE = "America/New_York"
GROUP_TYPES = {
    "characters": "Character", "narrators": "Narrator", "timepoints": "TimePoint",
    "places": "Place", "narrative_goals": "NarrativeGoal", "emotions": "Emotion",
    "letters": "Letter",
}
NON_ENGLISH_SCRIPT = re.compile("[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\u0400-\u04ff\u4e00-\u9fff]")


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _writable_output(path: Path) -> Path:
    resolved = Path(path).resolve()
    if resolved.is_relative_to((PROJECT_ROOT / "test_outputs").resolve()):
        raise ValueError("test_outputs is a read-only archive; choose an output directory outside it")
    return resolved


def _new_run_directory(output_dir: Path) -> Path:
    root = _writable_output(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now(ZoneInfo(RUN_TIMEZONE))
    name = f"{RUN_PREFIX}_{now:%Y-%m-%d_%A_%H-%M-%S}"
    for index in range(10000):
        candidate = root / (name if index == 0 else f"{name}_{index:02d}")
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        return candidate
    raise FileExistsError("Could not allocate a unique run directory")


def _textual_contract(schema_path: Path = DEFAULT_SCHEMA_PATH) -> dict:
    """Reuse graph attribute names, types, and optionality, without graph bookkeeping."""
    result = {}
    for item in extract_schema_contract(schema_path)["node_contracts"]:
        if "NarrativeNode" not in item["labels"]:
            continue
        kind = next(label for label in item["labels"] if label != "NarrativeNode")
        result[kind] = {
            name: specification for name, specification in item["properties"].items()
            if name not in {"graph_id", "type"}
        }
    return result


def build_plan_prompt(story_topic: str, story_overview: str, letter_count: int,
                      contract: dict | None = None) -> str:
    contract = _textual_contract() if contract is None else contract
    return f"""You are a constrained textual narrative planner.
Create a minimal initial textual plan for an epistolary story. Establish only
the coherent core; do not write the letters or add a literary revision stage.

{build_shared_story_brief(story_topic, story_overview, letter_count)}

MANDATORY LETTER ROLE PLAN:
{render_role_plan(letter_count)}

AUTHORITATIVE TEXTUAL ATTRIBUTE CONTRACT:
{_json(contract)}

The attribute contract is derived from graph planning. Preserve its mandatory
flags and data types. Only graph_id and type bookkeeping have been removed.
Use the same narrative information, not an additional detailed planning rubric.

OUTPUT CONTRACT:
Return one JSON object, without Markdown fences, with exactly these fields:
- global_plan: a concise English statement of the overall narrative objectives
  and direction consistent with STORY OVERVIEW. Do not require an extra detailed ending.
- characters: an array of Character records, including C1 and C2.
- narrators: an array of Narrator records, including N1 and N2.
  Set N1.character_id=C1 and N2.character_id=C2.
- timepoints: an array of TimePoint records, including T1 through T{letter_count}.
  Their writing times progress in letter order.
- places: an array of Place records.
- narrative_goals: an array of NarrativeGoal records.
- emotions: an array of Emotion records.
- letters: exactly {letter_count} Letter records, with the exact IDs, numbers,
  roles, writing TimePoints, and acts in the role plan.
- support: an object mapping any necessary additional narrative type to an
  array of records using that type's attribute contract; otherwise an empty object.

Each record is a flat object containing its contract attributes. IDs must be
globally unique and references must resolve to records of the appropriate type.
Include every mandatory attribute. Optional attributes remain optional.
Vocabulary and sentence patterns belong to characters; tone belongs to letters.
Do not require a separate, richer voice profile for every letter.
An intended_effect describes the writer's aim, not a guaranteed recipient reaction.
Optional knowledge_before and knowledge_after refer to KnowledgeState records.

Use ordinary English descriptions inside records, without nodes, edges,
relationship triples, or letter prose. Each letter after L1 replies only to its
immediate predecessor. Use that predecessor's recorded plan for prior correspondence.
Do not invent a separate detailed prior-correspondence summary for every letter.
Prefer richer Letter descriptions over unnecessary additional records.
Do not add Motif, Theme, Secret, Fragment, Claim, KnowledgeState, or Denouement
records unless necessary for narrative constraints, as in the minimal graph skeleton.
Do not add fields outside the attribute contract. Do not pad optional fields.
""".strip()


def _matches_type(value, type_name: str) -> bool:
    if type_name.startswith("STRING"):
        return isinstance(value, str)
    if type_name.startswith("INTEGER"):
        return type(value) is int
    if type_name.startswith("BOOLEAN"):
        return type(value) is bool
    if type_name.startswith("LIST<STRING"):
        return isinstance(value, list) and all(isinstance(item, str) for item in value)
    if type_name.startswith("LIST<NOTHING"):
        return value == []
    return False


def validate_plan(plan: dict, letter_count: int, contract: dict) -> None:
    """Validate the saved format and role/reference integrity, without a literary judge."""
    roles = letter_role_assignments(letter_count)
    expected = {"global_plan", "support", *GROUP_TYPES}
    if not isinstance(plan, dict) or set(plan) != expected:
        raise ValueError("Plan has missing or unsupported top-level fields")
    if not isinstance(plan["global_plan"], str) or not plan["global_plan"].strip():
        raise ValueError("global_plan must be a nonempty English description")
    groups = []
    for group, kind in GROUP_TYPES.items():
        if not isinstance(plan[group], list):
            raise ValueError(f"{group} must be an array")
        groups.append((kind, plan[group]))
    if not isinstance(plan["support"], dict):
        raise ValueError("support must be an object")
    for kind, records in plan["support"].items():
        if kind not in contract or kind in GROUP_TYPES.values() or not isinstance(records, list):
            raise ValueError("support contains an unsupported type or record collection")
        groups.append((kind, records))
    indexed = {}
    for kind, records in groups:
        attributes = contract[kind]
        required = {name for name, spec in attributes.items() if spec["mandatory"]}
        for record in records:
            if not isinstance(record, dict) or not required.issubset(record) or set(record) - set(attributes):
                raise ValueError(f"Invalid or missing attributes in {kind} record")
            for name, value in record.items():
                if not any(_matches_type(value, entry) for entry in attributes[name]["types"]):
                    raise ValueError(f"Invalid data type for {kind}.{name}")
            identifier = record["id"]
            if not identifier.strip() or identifier in indexed:
                raise ValueError("Plan IDs must be nonempty and globally unique")
            indexed[identifier] = (kind, record)
    if NON_ENGLISH_SCRIPT.search(_json(plan)):
        raise ValueError("Generated plan content must be in English")

    def require_reference(identifier, kind):
        if not isinstance(identifier, str) or identifier not in indexed or indexed[identifier][0] != kind:
            raise ValueError(f"Unresolved {kind} reference")

    for identifier, kind in (("C1", "Character"), ("C2", "Character"),
                             ("N1", "Narrator"), ("N2", "Narrator")):
        require_reference(identifier, kind)
    for narrator, character in (("N1", "C1"), ("N2", "C2")):
        if indexed[narrator][1].get("character_id") != character:
            raise ValueError("Narrator must correspond to the assigned writer")
    if len(plan["letters"]) != letter_count:
        raise ValueError(f"Expected exactly {letter_count} letters")
    letters = {record["id"]: record for record in plan["letters"]}
    for role in roles:
        record = letters.get(role["id"])
        if record is None or any(record.get(key) != value for key, value in role.items()):
            raise ValueError("Letter numbers, roles, timepoints, or acts differ from the shared plan")
    reference_types = {
        "writer_id": "Character", "receiver_id": "Character", "character_id": "Character",
        "narrator_id": "Narrator", "timepoint_id": "TimePoint", "place_id": "Place",
        "goal_id": "NarrativeGoal", "emotion_id": "Emotion",
        "knowledge_before": "KnowledgeState", "knowledge_after": "KnowledgeState",
    }
    for _, record in indexed.values():
        for field, kind in reference_types.items():
            if field in record:
                require_reference(record[field], kind)


def build_letter_context(plan: dict, number: int) -> dict:
    """Select local plan records only; never inspect generated letter files."""
    letters = {record["number"]: record for record in plan["letters"]}
    if type(number) is not int or number not in letters:
        raise ValueError("Target letter number is not in the plan")
    indexed = {}
    for group, kind in GROUP_TYPES.items():
        for record in plan[group]:
            indexed[record["id"]] = (kind, record)
    for kind, records in plan["support"].items():
        for record in records:
            indexed[record["id"]] = (kind, record)
    # The mandatory response chain connects the preceding and following letter.
    local_letters = [letters[n] for n in (number - 1, number, number + 1) if n in letters]
    selected = {record["id"] for record in local_letters}
    selected.update((letters[number]["writer_id"], letters[number]["receiver_id"]))
    # Resolve local and one additional layer of support; never expand to distant letters.
    for _ in range(2):
        additions = set()
        for identifier in selected:
            for value in indexed[identifier][1].values():
                candidates = value if isinstance(value, list) else [value]
                for candidate in candidates:
                    if isinstance(candidate, str) and candidate in indexed and indexed[candidate][0] != "Letter":
                        additions.add(candidate)
        selected.update(additions)
    return {
        "global_plan": plan["global_plan"],
        "target_letter": letters[number],
        "related_letter_plans": [record for record in local_letters if record["number"] != number],
        "relevant_records": [
            {"kind": indexed[key][0], "details": indexed[key][1]}
            for key in sorted(selected) if indexed[key][0] != "Letter"
        ],
    }


def build_letter_prompt(plan: dict, number: int) -> str:
    context = build_letter_context(plan, number)
    return f"""ROLE_AND_TASK
Write the target letter of an epistolary novel using the textual plan below.

GENERATION_SETTINGS
{_json({'letter_count': len(plan['letters']), 'language': 'English', 'target_length': '1 to 3 pages per letter'})}

GLOBAL_NARRATIVE_OBJECTIVES
{context['global_plan']}

TARGET_LETTER
{_json(context['target_letter'])}

RELATED_LETTER_PLANS
{_json(context['related_letter_plans'])}

RELEVANT_CHARACTER_AND_SUPPORT_CONTEXT
{_json(context['relevant_records'])}

NARRATIVE_CONSTRAINTS
{letter_narrative_constraints('plan')}

Only planning records are supplied. Earlier finished letters are unavailable.
Realize the target letter's goal and narrative function within the global direction.
Do not invent unplanned major revelations or commitments that later letters would
need to acknowledge. Do not write other letters or revise the plan.

OUTPUT_CONTRACT
Return only the finished English letter, with an appropriate salutation and
signature. Omit commentary, JSON, and other letters.
""".strip()


def _request(client, settings: OpenAIConfig, prompt: str, *, json_output: bool = False) -> str:
    try:
        response = client.responses.create(
            model=settings.model, reasoning={"effort": settings.reasoning_effort},
            input=prompt, text={"format": {"type": "json_object" if json_output else "text"}},
            store=False,
        )
        raw = (response.output_text or "").strip()
        if response.status != "completed" or not raw:
            raise ModelAPIError("Model response was incomplete or contained no output")
        return raw
    except APIError as exc:
        detail = type(exc).__name__
        if isinstance(exc, APIStatusError):
            detail += f" (HTTP {exc.status_code})"
        raise ModelAPIError(detail) from None


def create_plan(*, story_topic: str, story_overview: str,
                config_path: Path = DEFAULT_CONFIG_PATH,
                output_dir: Path = OUTPUT_DIR) -> Path:
    """Save only plan.txt in a timestamped directory and return its path."""
    config_path = Path(config_path)
    settings = OpenAIConfig.from_json(config_path)
    configuration = json.loads(config_path.read_text(encoding="utf-8"))
    count = configuration.get("letter_count", DEFAULT_LETTER_COUNT)
    contract = _textual_contract()
    prompt = build_plan_prompt(story_topic, story_overview, count, contract)
    output_dir = _writable_output(Path(output_dir))
    truststore.inject_into_ssl()
    with OpenAI(api_key=settings.api_key, base_url=settings.base_url,
                timeout=settings.timeout_seconds, max_retries=settings.max_retries) as client:
        turn_prompt = prompt
        for attempt in (1, 2):
            raw = _request(client, settings, turn_prompt, json_output=True)
            try:
                plan = json.loads(raw)
                validate_plan(plan, count, contract)
            except (ValueError, TypeError) as exc:
                if attempt == 2:
                    raise ValueError(f"Plan remained invalid after one structural repair: {exc}") from None
                turn_prompt = (prompt + "\n\nPREVIOUS INVALID OUTPUT\n" + raw
                               + "\n\nSTRUCTURAL VALIDATION FAILURE\n" + str(exc)
                               + "\nReturn a complete corrected plan, not a patch."
                               " Preserve the original narrative constraints; do not perform literary revision.")
                continue
            folder = _new_run_directory(output_dir)
            plan_path = folder / "plan.txt"
            save_letter(plan_path, _json(plan))
            return plan_path
    raise AssertionError("Plan generation exhausted unexpectedly")


def generate_letters_from_plan(plan_path: Path, *,
                               config_path: Path = DEFAULT_CONFIG_PATH) -> list[Path]:
    """Read a saved plan and write/resume all letters in that same run directory.

    The saved plan determines the count, even if letter_count in config changes.
    Each request contains only its prompt, with no conversation or prose history.
    """
    plan_path = Path(plan_path)
    if plan_path.is_dir():
        plan_path /= "plan.txt"
    plan_path = _writable_output(plan_path)
    folder = plan_path.parent
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or not isinstance(plan.get("letters"), list):
        raise ValueError("Saved plan must contain a letters array")
    count = len(plan["letters"])
    validate_plan(plan, count, _textual_contract())
    settings = OpenAIConfig.from_json(Path(config_path))
    path = folder / "text_plan_letters.txt"
    completed = read_saved_letters(path, count)
    if len(completed) == count:
        return [path]
    failures = []
    truststore.inject_into_ssl()
    with OpenAI(api_key=settings.api_key, base_url=settings.base_url,
                timeout=settings.timeout_seconds, max_retries=settings.max_retries) as client:
        for number in range(len(completed) + 1, count + 1):
            prompt = build_letter_prompt(plan, number)
            try:
                prose = _request(client, settings, prompt)
                save_letters(path, [*completed, prose])
                completed.append(prose)
            except ModelAPIError:
                failures.append(number)
                break
    if failures:
        raise ModelAPIError(f"Letter generation failed for {failures}; rerun with the same plan to resume.")
    return [path]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    planning = commands.add_parser("plan", help="Create and save a new textual plan")
    planning.add_argument("--topic", required=True)
    planning.add_argument("--overview-file", type=Path, required=True)
    planning.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    planning.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    writing = commands.add_parser("letters", help="Write letters from an existing plan.txt")
    writing.add_argument("plan_path", type=Path)
    writing.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    if args.command == "plan":
        print(create_plan(story_topic=args.topic,
                          story_overview=args.overview_file.read_text(encoding="utf-8"),
                          config_path=args.config, output_dir=args.output_dir))
    else:
        for path in generate_letters_from_plan(args.plan_path, config_path=args.config):
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
