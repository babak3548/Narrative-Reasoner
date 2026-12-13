"""Generate and atomically persist a minimal, schema-valid story skeleton."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import truststore
from neo4j import GraphDatabase

from openai_client import openai_session
from narrative_planning_contract import build_shared_story_brief, render_role_plan

from narrative_graph_improver import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_LETTER_COUNT,
    DEFAULT_SCHEMA_PATH,
    DEFAULT_VALIDATION_RULES_PATH,
    GRAPH_ID_PATTERN,
    Neo4jConfig,
    PROJECT_ROOT,
    ValidationReport,
    ValidationRuleResult,
    compact_schema_contract,
    extract_schema_contract,
)


_NON_ENGLISH_SCRIPT_PATTERN = re.compile(
    "["
    "\u0600-\u06ff"
    "\u0750-\u077f"
    "\u08a0-\u08ff"
    "\u0400-\u04ff"
    "\u4e00-\u9fff"
    "]"
)
_EXPECTED_TOP_LEVEL_FIELDS = {
    "graph_id",
    "nodes",
    "relationships",
}


class InvalidSkeletonPayloadError(ValueError):
    """Raised when model returns JSON that violates the graph contract."""


class StoryGraphAlreadyExistsError(ValueError):
    """Raised before generation when the requested graph_id already exists."""


class SkeletonRuleViolationError(ValueError):
    """Raised inside the write transaction so an invalid graph is rolled back."""

    def __init__(self, report: ValidationReport) -> None:
        self.report = report
        counts = ", ".join(
            f"{item.rule_id}={item.violation_count}"
            for item in report.results
            if not item.passed
        )
        super().__init__(f"Generated graph violates Cypher rules: {counts}")


@dataclass(frozen=True)
class GraphContracts:
    """Schema and validation rules loaded from the project source files."""

    full_schema: dict[str, Any]
    compact_schema: dict[str, Any]
    rules: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class StorySkeletonResult:
    """Observable result of a successfully committed skeleton graph."""

    graph_id: str
    prompt: str
    raw_response: str
    graph_payload: dict[str, Any]
    node_count: int
    relationship_count: int
    validation_report: ValidationReport
    attempts: tuple[dict[str, Any], ...]


class StorySkeletonGenerator:
    """Build a prompt, call model, validate JSON, and create a Neo4j graph."""

    def __init__(
        self,
        *,
        graph_id: str,
        driver: Any | None = None,
        database: str | None = None,
        schema_path: Path = DEFAULT_SCHEMA_PATH,
        rules_path: Path = DEFAULT_VALIDATION_RULES_PATH,
    ) -> None:
        if not isinstance(graph_id, str) or not GRAPH_ID_PATTERN.fullmatch(
            graph_id
        ):
            raise ValueError(
                "graph_id must start with an English letter and contain only "
                "English letters, digits, underscores, or hyphens"
            )
        self._graph_id = graph_id
        self._driver = driver
        self._database = database
        self._schema_path = schema_path
        self._rules_path = rules_path

    @classmethod
    def from_config(
        cls,
        config_path: Path = DEFAULT_CONFIG_PATH,
        *,
        schema_path: Path = DEFAULT_SCHEMA_PATH,
        rules_path: Path = DEFAULT_VALIDATION_RULES_PATH,
    ) -> "StorySkeletonGenerator":
        """Create a generator with the project's existing Neo4j configuration."""

        config = Neo4jConfig.from_json(config_path)
        truststore.inject_into_ssl()
        driver = GraphDatabase.driver(
            config.uri,
            auth=(config.username, config.password),
        )
        driver.verify_connectivity()
        return cls(
            graph_id=config.graph_id,
            driver=driver,
            database=config.database,
            schema_path=schema_path,
            rules_path=rules_path,
        )

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()

    @property
    def graph_id(self) -> str:
        """Return the graph namespace loaded from project configuration."""

        return self._graph_id

    def __enter__(self) -> "StorySkeletonGenerator":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def create_story_skeleton(
        self,
        *,
        story_topic: str,
        story_overview: str,
        letter_count: int = DEFAULT_LETTER_COUNT,
        llm_output_path: Path | None = None,
    ) -> StorySkeletonResult:
        """Generate and atomically commit a graph, with one in-thread repair."""

        graph_id = self._graph_id
        self.validate_inputs(
            story_topic=story_topic,
            story_overview=story_overview,
            letter_count=letter_count,
        )
        self._require_database()
        if self.graph_exists():
            raise StoryGraphAlreadyExistsError(
                f"Graph {graph_id!r} already exists"
            )

        prompt = self.build_skeleton_prompt(
            story_topic=story_topic,
            story_overview=story_overview,
            letter_count=letter_count,
        )
        attempts: list[dict[str, Any]] = []
        turn_prompt = prompt

        with openai_session() as thread:
            for attempt_number in (1, 2):
                raw_response = ""
                try:
                    raw_response = self._run_model_turn(thread, turn_prompt)
                    graph_payload = self.parse_graph_json(raw_response)
                    self.validate_graph_payload(
                        graph_payload,
                        expected_letter_count=letter_count,
                    )
                    validation_report = self.create_graph_in_transaction(
                        graph_payload
                    )
                except (
                    InvalidSkeletonPayloadError,
                    SkeletonRuleViolationError,
                ) as exc:
                    failure = self.describe_generation_failure(exc)
                    attempts.append(
                        {
                            "attempt_number": attempt_number,
                            "prompt": turn_prompt,
                            "raw_response": raw_response,
                            "status": "failed",
                            "failure": failure,
                        }
                    )
                    self._write_attempt_log(
                        llm_output_path,
                        initial_prompt=prompt,
                        attempts=attempts,
                        final_status=(
                            "failed" if attempt_number == 2 else "retrying"
                        ),
                    )
                    if attempt_number == 2:
                        raise
                    turn_prompt = self.build_repair_prompt(
                        failure=failure,
                        letter_count=letter_count,
                    )
                    continue

                attempts.append(
                    {
                        "attempt_number": attempt_number,
                        "prompt": turn_prompt,
                        "raw_response": raw_response,
                        "status": "succeeded",
                        "failure": None,
                    }
                )
                self._write_attempt_log(
                    llm_output_path,
                    initial_prompt=prompt,
                    attempts=attempts,
                    final_status="succeeded",
                    graph_payload=graph_payload,
                    validation_report=validation_report,
                )
                return StorySkeletonResult(
                    graph_id=graph_id,
                    prompt=prompt,
                    raw_response=raw_response,
                    graph_payload=graph_payload,
                    node_count=len(graph_payload["nodes"]),
                    relationship_count=len(graph_payload["relationships"]),
                    validation_report=validation_report,
                    attempts=tuple(attempts),
                )

        raise AssertionError("Story skeleton generation exhausted unexpectedly")

    def load_graph_contracts(self) -> GraphContracts:
        """Load the existing schema and Cypher rules without duplicating them."""

        full_schema = extract_schema_contract(self._schema_path)
        try:
            rules_document = json.loads(
                self._rules_path.read_text(encoding="utf-8")
            )
            raw_rules = rules_document["rules"]
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            raise ValueError(
                f"Invalid validation rules file at {self._rules_path}: {exc}"
            ) from exc
        if not isinstance(raw_rules, list) or not raw_rules:
            raise ValueError("Validation rules must be a non-empty list")

        rules = []
        required_fields = (
            "id",
            "type",
            "title",
            "description",
            "cypher_query",
        )
        for index, rule in enumerate(raw_rules):
            if not isinstance(rule, dict) or not set(required_fields).issubset(
                rule
            ):
                raise ValueError(f"Invalid validation rule at index {index}")
            rules.append({name: rule[name] for name in required_fields})

        return GraphContracts(
            full_schema=full_schema,
            compact_schema=compact_schema_contract(full_schema),
            rules=tuple(rules),
        )

    def validate_inputs(
        self,
        *,
        story_topic: str,
        story_overview: str,
        letter_count: int = DEFAULT_LETTER_COUNT,
    ) -> None:
        """Validate stable caller-controlled inputs before spending an SDK call."""

        if not isinstance(story_topic, str) or not story_topic.strip():
            raise ValueError("story_topic must be a non-empty string")
        if not isinstance(story_overview, str) or not story_overview.strip():
            raise ValueError("story_overview must be a non-empty string")
        if isinstance(letter_count, bool) or not isinstance(letter_count, int):
            raise ValueError("letter_count must be an integer")
        if letter_count < 1:
            raise ValueError("letter_count must be at least 1")

    def build_skeleton_prompt(
        self,
        *,
        story_topic: str,
        story_overview: str,
        letter_count: int = DEFAULT_LETTER_COUNT,
    ) -> str:
        """Build the complete deterministic English prompt for model."""

        graph_id = self._graph_id
        self.validate_inputs(
            story_topic=story_topic,
            story_overview=story_overview,
            letter_count=letter_count,
        )
        contracts = self.load_graph_contracts()
        prompt_rules = [
            {
                "id": rule["id"],
                "type": rule["type"],
                "title": rule["title"],
                "description": rule["description"],
            }
            for rule in contracts.rules
        ]
        output_shape = {
            "graph_id": graph_id,
            "nodes": [
                {
                    "labels": ["NarrativeNode", "Letter"],
                    "properties": {
                        "graph_id": graph_id,
                        "id": "L1",
                        "type": "Letter",
                        "label": "Letter 1",
                        "description": "English description",
                        "act": 1,
                        "all_other_mandatory_schema_properties": "...",
                    },
                }
            ],
            "relationships": [
                {
                    "type": "WROTE",
                    "source_id": "CHARACTER_ID",
                    "target_id": "L1",
                    "properties": {
                        "graph_id": graph_id,
                        "id": "R1",
                        "type": "WROTE",
                        "label": "English relationship label",
                        "all_other_mandatory_schema_properties": "...",
                    },
                }
            ],
        }
        letter_role_plan = render_role_plan(letter_count)
        shared_brief = build_shared_story_brief(story_topic, story_overview, letter_count)
        response_chain = "\n".join(
            f"L{number} RESPONDS_TO L{number - 1}"
            for number in range(2, letter_count + 1)
        )
        time_chain = "\n".join(
            f"T{number - 1} BEFORE T{number}"
            for number in range(2, letter_count + 1)
        )

        return f"""You are a constrained narrative-graph architect.

Create a minimal initial graph skeleton for an epistolary story. This graph will
later be expanded through repeated local-context improvement calls, so establish
only the coherent core and leave secondary detail for later rounds.

GRAPH ID:
{json.dumps(graph_id, ensure_ascii=False)}

{shared_brief}

AUTHORITATIVE DB SCHEMA:
{json.dumps(contracts.compact_schema, ensure_ascii=False, indent=2)}

AUTHORITATIVE VALIDATION RULE SUMMARIES:
{json.dumps(prompt_rules, ensure_ascii=False, indent=2)}

REQUIREMENTS:

1. Return exactly {letter_count} Letter nodes.
2. Create the core entities required by the role plan: Character nodes C1 and
   C2, Narrator nodes N1 and N2, and writing TimePoint nodes T1 through
   T{letter_count}. Add all supporting nodes justified by the story, schema,
   narrative coherence, or validation rules. There is no minimum or maximum
   total node count.
3. Use the smallest coherent set of relationships that satisfies every schema
   requirement and every validation rule. Prefer richer Letter properties over
   extra optional nodes.
4. Do not add decorative, redundant, or speculative nodes. Do not add Motif,
   Theme, Secret, Fragment, Claim, KnowledgeState, or Denouement nodes unless a
   supplied validation rule makes one strictly necessary. Every node must take
   part in at least one relationship, and all important narrative entities must
   belong to one connected component.
5. Use only labels, relationship types, and properties declared in DB SCHEMA.
6. Include every mandatory property with the exact schema data type.
7. Every node and relationship must use graph_id {json.dumps(graph_id)}.
8. Node IDs and relationship IDs must each be unique within the graph.
9. Every source_id and target_id must resolve to a node in this output.
10. All graph IDs, labels, descriptions, and property string values must be
    written in English. Translate the supplied story data when necessary.
11. Design the graph to satisfy every supplied validation rule summary. Do not
    merely claim compliance; make the graph structurally compliant.
12. Keep the graph useful as an initial skeleton for later local improvements.

MANDATORY LETTER ROLE PLAN:

Use these exact node IDs and role assignments. Do not swap, merge, or improvise
the writer, receiver, narrator, or writing TimePoint of any Letter:

{letter_role_plan}

For every Letter Li, create exactly one incoming WROTE relationship from its
listed writer, exactly one outgoing NARRATED_BY relationship to its listed
narrator, SENT_TO and ADDRESSED_TO relationships to the same listed receiver,
and exactly one outgoing OCCURS_AT relationship to its listed TimePoint. Set the
Letter properties writer_id, receiver_id, narrator_id, timepoint_id, and integer
act to the exact values in the plan. Set N1.character_id to C1 and
N2.character_id to C2.

MANDATORY RESPONSE CHAIN:

{response_chain}

For every RESPONDS_TO relationship above, the reply writer is deliberately the
receiver of the previous Letter. Do not create any other RESPONDS_TO
relationships.

MANDATORY TIME CHAIN:

{time_chain}

Create every BEFORE relationship above in exactly that direction so each reply
TimePoint is reachable from the previous Letter's TimePoint. Do not reverse a
BEFORE relationship and do not create a conflicting AFTER path.

OUTPUT CONTRACT:

- Return one JSON object only. Do not use Markdown or code fences.
- Use exactly these top-level fields: graph_id, nodes, relationships.
- Each node must contain exactly labels and properties.
- Each relationship must contain exactly type, source_id, target_id, properties.
- The sample below describes shape only. Replace placeholders and include all
  mandatory properties from DB SCHEMA.

{json.dumps(output_shape, ensure_ascii=False, indent=2)}

Before returning, internally check schema types, mandatory fields, exact Letter
count, ID uniqueness, reference integrity, English-only graph content, minimality,
and zero expected violations for all supplied rules.
""".strip()

    def call_openai_api(self, prompt: str) -> str:
        """Run one real OpenAI API turn and return its final response text."""

        with openai_session() as thread:
            return self._run_model_turn(thread, prompt)

    @staticmethod
    def _run_model_turn(thread: Any, prompt: str) -> str:
        """Run one turn on an existing thread and return non-empty text."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        result = thread.run(prompt)
        raw_response = result.final_response.strip()
        if not raw_response:
            raise InvalidSkeletonPayloadError(
                "OpenAI API returned an empty final_response"
            )
        return raw_response

    def build_repair_prompt(
        self,
        *,
        failure: Mapping[str, Any],
        letter_count: int,
    ) -> str:
        """Build the single repair turn sent on the original model thread."""

        return f"""Your previous story-skeleton response was rejected.

Repair that response using the exact failure details below. Return a complete
replacement JSON object, not a patch or explanation. Preserve graph_id
{json.dumps(self._graph_id)} and return exactly {letter_count} Letter nodes.
The replacement must obey the original schema, role plan, temporal chain,
response chain, output contract, and every validation rule.

FAILURE DETAILS:
{json.dumps(failure, ensure_ascii=False, indent=2, default=str)}

Return only the corrected JSON object. Do not use Markdown or code fences.
""".strip()

    @staticmethod
    def describe_generation_failure(exc: Exception) -> dict[str, Any]:
        """Return prompt-safe, log-safe details for a repairable failure."""

        if isinstance(exc, SkeletonRuleViolationError):
            failed_rules = []
            for result in exc.report.results:
                if result.passed:
                    continue
                failed_rules.append(
                    {
                        "rule_id": result.rule_id,
                        "rule_type": result.rule_type,
                        "title": result.title,
                        "violation_count": result.violation_count,
                        "violations": [dict(item) for item in result.violations],
                    }
                )
            return {
                "kind": "structural_rule_violation",
                "message": str(exc),
                "failed_rules": failed_rules,
            }

        details: dict[str, Any] = {
            "kind": "invalid_skeleton_payload",
            "message": str(exc),
        }
        cause = exc.__cause__
        if isinstance(cause, json.JSONDecodeError):
            details["json_error"] = {
                "message": cause.msg,
                "line": cause.lineno,
                "column": cause.colno,
                "position": cause.pos,
            }
        return details

    def _write_attempt_log(
        self,
        output_path: Path | None,
        *,
        initial_prompt: str,
        attempts: Sequence[Mapping[str, Any]],
        final_status: str,
        graph_payload: Mapping[str, Any] | None = None,
        validation_report: ValidationReport | None = None,
    ) -> None:
        """Write one aggregate JSON log containing every generation attempt."""

        if output_path is None:
            return
        output: dict[str, Any] = {
            "graph_id": self._graph_id,
            "final_status": final_status,
            "initial_prompt": initial_prompt,
            "attempt_count": len(attempts),
            "attempts": [dict(item) for item in attempts],
        }
        if graph_payload is not None:
            output["graph_payload"] = dict(graph_payload)
        if validation_report is not None:
            output["validation"] = {
                "passed": validation_report.passed,
                "rule_count": validation_report.rule_count,
                "total_violation_count": (
                    validation_report.total_violation_count
                ),
            }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                output,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )

    def parse_graph_json(self, raw_response: str) -> dict[str, Any]:
        """Parse a strict JSON object without repairing or guessing model output."""

        try:
            payload = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            raise InvalidSkeletonPayloadError(
                "model response is not valid JSON"
            ) from exc
        if not isinstance(payload, dict):
            raise InvalidSkeletonPayloadError(
                "model response must be one JSON object"
            )
        return payload

    def validate_graph_payload(
        self,
        payload: Mapping[str, Any],
        *,
        expected_letter_count: int,
    ) -> None:
        """Validate schema, identity, references, language, and model self-check."""

        if set(payload) != _EXPECTED_TOP_LEVEL_FIELDS:
            raise InvalidSkeletonPayloadError(
                "Skeleton JSON must contain exactly graph_id, nodes, and "
                "relationships"
            )
        expected_graph_id = self._graph_id
        if payload.get("graph_id") != expected_graph_id:
            raise InvalidSkeletonPayloadError(
                "Skeleton graph_id does not match the requested graph_id"
            )
        nodes = payload.get("nodes")
        relationships = payload.get("relationships")
        if not isinstance(nodes, list) or not nodes:
            raise InvalidSkeletonPayloadError("nodes must be a non-empty list")
        if not isinstance(relationships, list):
            raise InvalidSkeletonPayloadError("relationships must be a list")

        contracts = self.load_graph_contracts()
        node_contracts = {
            frozenset(item["labels"]): item["properties"]
            for item in contracts.full_schema["node_contracts"]
        }
        relationship_contracts = {
            item["type"]: item["properties"]
            for item in contracts.full_schema["relationship_contracts"]
        }

        node_ids = set()
        letter_count = 0
        for index, node in enumerate(nodes):
            if not isinstance(node, Mapping) or set(node) != {
                "labels",
                "properties",
            }:
                raise InvalidSkeletonPayloadError(
                    f"Node {index} must contain exactly labels and properties"
                )
            labels = node["labels"]
            properties = node["properties"]
            if not isinstance(labels, list) or not all(
                isinstance(label, str) and label for label in labels
            ):
                raise InvalidSkeletonPayloadError(
                    f"Node {index} labels must be non-empty strings"
                )
            if len(labels) != len(set(labels)):
                raise InvalidSkeletonPayloadError(
                    f"Node {index} contains duplicate labels"
                )
            if "NarrativeNode" not in labels:
                raise InvalidSkeletonPayloadError(
                    f"Node {index} must be a NarrativeNode"
                )
            property_contract = node_contracts.get(frozenset(labels))
            if property_contract is None:
                raise InvalidSkeletonPayloadError(
                    f"Node {index} has no matching schema contract: {labels!r}"
                )
            self._validate_properties(
                properties,
                property_contract,
                context=f"Node {index}",
            )
            if properties["graph_id"] != expected_graph_id:
                raise InvalidSkeletonPayloadError(
                    f"Node {index} has the wrong graph_id"
                )
            if properties["type"] not in labels:
                raise InvalidSkeletonPayloadError(
                    f"Node {index} type property is inconsistent with labels"
                )
            node_id = properties["id"]
            if not isinstance(node_id, str) or not node_id:
                raise InvalidSkeletonPayloadError(
                    f"Node {index} id must be a non-empty string"
                )
            if node_id in node_ids:
                raise InvalidSkeletonPayloadError(
                    f"Duplicate node id: {node_id!r}"
                )
            node_ids.add(node_id)
            if "Letter" in labels:
                letter_count += 1
            self._validate_english_content(node, context=f"Node {index}")

        if letter_count != expected_letter_count:
            raise InvalidSkeletonPayloadError(
                f"Expected {expected_letter_count} Letter nodes, got {letter_count}"
            )

        relationship_ids = set()
        for index, relationship in enumerate(relationships):
            if not isinstance(relationship, Mapping) or set(relationship) != {
                "type",
                "source_id",
                "target_id",
                "properties",
            }:
                raise InvalidSkeletonPayloadError(
                    f"Relationship {index} has invalid fields"
                )
            relationship_type = relationship["type"]
            property_contract = relationship_contracts.get(relationship_type)
            if property_contract is None:
                raise InvalidSkeletonPayloadError(
                    f"Unsupported relationship type: {relationship_type!r}"
                )
            properties = relationship["properties"]
            self._validate_properties(
                properties,
                property_contract,
                context=f"Relationship {index}",
            )
            if properties["graph_id"] != expected_graph_id:
                raise InvalidSkeletonPayloadError(
                    f"Relationship {index} has the wrong graph_id"
                )
            if properties["type"] != relationship_type:
                raise InvalidSkeletonPayloadError(
                    f"Relationship {index} type property is inconsistent"
                )
            relationship_id = properties["id"]
            if not isinstance(relationship_id, str) or not relationship_id:
                raise InvalidSkeletonPayloadError(
                    f"Relationship {index} id must be a non-empty string"
                )
            if relationship_id in relationship_ids:
                raise InvalidSkeletonPayloadError(
                    f"Duplicate relationship id: {relationship_id!r}"
                )
            relationship_ids.add(relationship_id)
            for endpoint_name in ("source_id", "target_id"):
                if relationship[endpoint_name] not in node_ids:
                    raise InvalidSkeletonPayloadError(
                        f"Relationship {index} has unknown {endpoint_name}: "
                        f"{relationship[endpoint_name]!r}"
                    )
            self._validate_english_content(
                relationship,
                context=f"Relationship {index}",
            )

    def create_graph_in_transaction(
        self,
        payload: Mapping[str, Any],
    ) -> ValidationReport:
        """Create and validate the graph in one atomic Neo4j transaction."""

        self._require_database()
        graph_id = payload["graph_id"]
        if graph_id != self._graph_id:
            raise InvalidSkeletonPayloadError(
                "Skeleton graph_id does not match the configured graph_id"
            )
        contracts = self.load_graph_contracts()

        def create_and_validate(transaction: Any) -> ValidationReport:
            existing_count = transaction.run(
                "MATCH (node {graph_id: $graph_id}) RETURN count(node) AS count",
                graph_id=graph_id,
            ).single(strict=True)["count"]
            if existing_count:
                raise StoryGraphAlreadyExistsError(
                    f"Graph {graph_id!r} already exists"
                )

            for node in payload["nodes"]:
                labels = ":".join(
                    self._cypher_identifier(label) for label in node["labels"]
                )
                transaction.run(
                    f"CREATE (node:{labels}) SET node = $properties",
                    properties=dict(node["properties"]),
                ).consume()

            for relationship in payload["relationships"]:
                relationship_type = self._cypher_identifier(
                    relationship["type"]
                )
                record = transaction.run(
                    f"""
                    MATCH (source {{
                      graph_id: $graph_id,
                      id: $source_id
                    }})
                    MATCH (target {{
                      graph_id: $graph_id,
                      id: $target_id
                    }})
                    CREATE (source)-[relationship:{relationship_type}]->(target)
                    SET relationship = $properties
                    RETURN count(relationship) AS count
                    """.strip(),
                    graph_id=graph_id,
                    source_id=relationship["source_id"],
                    target_id=relationship["target_id"],
                    properties=dict(relationship["properties"]),
                ).single(strict=True)
                if record["count"] != 1:
                    raise InvalidSkeletonPayloadError(
                        "A relationship endpoint could not be resolved"
                    )

            report = self.run_validation_rules(
                transaction,
                graph_id=graph_id,
                rules=contracts.rules,
            )
            if not report.passed:
                raise SkeletonRuleViolationError(report)
            return report

        with self._driver.session(database=self._database) as session:
            return session.execute_write(create_and_validate)

    def run_validation_rules(
        self,
        transaction: Any,
        *,
        graph_id: str,
        rules: Sequence[Mapping[str, Any]] | None = None,
    ) -> ValidationReport:
        """Run the project's Cypher rules inside the current transaction."""

        selected_rules = rules or self.load_graph_contracts().rules
        results = []
        for rule in selected_rules:
            rule_query = rule["cypher_query"].strip().rstrip(";")
            scoped_query = (
                "CALL () {\n"
                + rule_query
                + "\n}\nWITH *\n"
                + "WHERE graph_id = $graph_id\nRETURN *"
            )
            records = transaction.run(
                scoped_query,
                graph_id=graph_id,
            )
            violations = tuple(dict(record) for record in records)
            results.append(
                ValidationRuleResult(
                    rule_id=rule["id"],
                    rule_type=rule["type"],
                    title=rule["title"],
                    violations=violations,
                )
            )
        return ValidationReport(graph_id=graph_id, results=tuple(results))

    def graph_exists(self) -> bool:
        """Return whether Neo4j contains the graph configured for the project."""

        self._require_database()
        graph_id = self._graph_id
        records, _, _ = self._driver.execute_query(
            """
            MATCH (node {graph_id: $graph_id})
            RETURN count(node) > 0 AS exists
            """.strip(),
            parameters_={"graph_id": graph_id},
            database_=self._database,
            routing_="r",
        )
        return bool(records[0]["exists"])

    def _validate_properties(
        self,
        properties: Any,
        contract: Mapping[str, Mapping[str, Any]],
        *,
        context: str,
    ) -> None:
        if not isinstance(properties, Mapping):
            raise InvalidSkeletonPayloadError(
                f"{context} properties must be an object"
            )
        unsupported = set(properties) - set(contract)
        if unsupported:
            raise InvalidSkeletonPayloadError(
                f"{context} has unsupported properties: {sorted(unsupported)!r}"
            )
        missing = {
            name
            for name, specification in contract.items()
            if specification["mandatory"] and name not in properties
        }
        if missing:
            raise InvalidSkeletonPayloadError(
                f"{context} is missing mandatory properties: {sorted(missing)!r}"
            )
        for name, value in properties.items():
            if value is None:
                raise InvalidSkeletonPayloadError(
                    f"{context}.{name} cannot be null"
                )
            allowed_types = contract[name]["types"]
            if not any(
                self._matches_schema_type(value, property_type)
                for property_type in allowed_types
            ):
                raise InvalidSkeletonPayloadError(
                    f"{context}.{name} has the wrong data type"
                )

    @staticmethod
    def _matches_schema_type(value: Any, property_type: str) -> bool:
        if property_type.startswith("STRING"):
            return isinstance(value, str)
        if property_type.startswith("INTEGER"):
            return isinstance(value, int) and not isinstance(value, bool)
        if property_type.startswith("BOOLEAN"):
            return isinstance(value, bool)
        if property_type.startswith("LIST<STRING"):
            return isinstance(value, list) and all(
                isinstance(item, str) for item in value
            )
        if property_type.startswith("LIST<NOTHING"):
            return isinstance(value, list) and not value
        return False

    def _validate_english_content(self, value: Any, *, context: str) -> None:
        if isinstance(value, str):
            if _NON_ENGLISH_SCRIPT_PATTERN.search(value):
                raise InvalidSkeletonPayloadError(
                    f"{context} contains non-English script text: {value!r}"
                )
            return
        if isinstance(value, Mapping):
            for key, nested_value in value.items():
                self._validate_english_content(key, context=context)
                self._validate_english_content(nested_value, context=context)
            return
        if isinstance(value, list):
            for item in value:
                self._validate_english_content(item, context=context)

    @staticmethod
    def _cypher_identifier(value: str) -> str:
        return "`" + value.replace("`", "``") + "`"

    def _require_database(self) -> None:
        if self._driver is None or not self._database:
            raise RuntimeError(
                "Neo4j is not configured; use StorySkeletonGenerator.from_config()"
            )


def write_story_skeleton_result(
    result: StorySkeletonResult,
    output_path: Path,
) -> Path:
    """Persist the complete SDK response and committed graph result as JSON."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "graph_id": result.graph_id,
        "prompt": result.prompt,
        "raw_response": result.raw_response,
        "graph_payload": result.graph_payload,
        "node_count": result.node_count,
        "relationship_count": result.relationship_count,
        "attempts": list(result.attempts),
        "validation": {
            "passed": result.validation_report.passed,
            "rule_count": result.validation_report.rule_count,
            "total_violation_count": (
                result.validation_report.total_violation_count
            ),
        },
    }
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    """Create a skeleton from a topic and a UTF-8 story overview file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--overview-file", type=Path, required=True)
    args = parser.parse_args(argv)
    overview = args.overview_file.read_text(encoding="utf-8")
    config = Neo4jConfig.from_json()
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    output_path = (
        PROJECT_ROOT / "outputs"
        / f"{config.graph_id}_story_skeleton_{timestamp}.json"
    )
    with StorySkeletonGenerator.from_config() as generator:
        generator.create_story_skeleton(
            story_topic=args.topic,
            story_overview=overview,
            letter_count=config.letter_count,
            llm_output_path=output_path,
        )
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
