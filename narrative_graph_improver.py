"""Narrative graph context, proposal generation, and safe trial mutations.

LLM proposals are never applied directly to the source graph.  The mutation
methods in this module operate on a namespaced temporary copy in Neo4j so that a
proposal can be validated before any later commit workflow is considered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

import truststore
from neo4j import GraphDatabase

from improvement_csv_log import LogEvent, logged_operation, utc_now
from openai_client import ModelSession


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SCHEMA_PATH = PROJECT_ROOT / "db_schema.json"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"
DEFAULT_VALIDATION_RULES_PATH = PROJECT_ROOT / "narrative_validation_rules.json"
GRAPH_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
TARGET_NODE_TYPES = ("Letter", "Character", "NarrativeGoal", "Emotion")
DEFAULT_MAX_NEIGHBOR_NODES = 10

# Default story size; callers can request any positive number of letters.
DEFAULT_LETTER_COUNT = 3
DEFAULT_LETTER_IDS = tuple(
    f"L{number}" for number in range(1, DEFAULT_LETTER_COUNT + 1)
)
SUPPORTED_PROPOSAL_OPERATIONS = frozenset(
    {
        "create_node",
        "delete_node",
        "create_relationship",
        "delete_relationship",
        "set_node_property",
        "set_relationship_property",
    }
)

SEMANTIC_DIMENSIONS: dict[str, dict[str, str]] = {
    "motivational_depth": {
        "title": "Motivational depth",
        "definition": (
            "Evaluate whether the reasons behind a character's action, decision, "
            "or narrative element are specific, psychologically plausible, and meaningfully "
            "connected to the character's desires, fears, history, or current "
            "situation. The represented style plan for vocabulary, tone, sentence "
            "pattern, and self-disclosure should express that motive in a way "
            "consistent with the writer's identity and situation."
        ),
        "exclusion": (
            "Do not reward the mere presence of a goal, motivation property, or "
            "HAS_GOAL relationship, or stylistic fields by themselves. The represented "
            "motivation and style plan must jointly make the character's behavior "
            "more understandable and convincing."
        ),
    },
    "conflict_and_stakes": {
        "title": "Conflict and stakes",
        "definition": (
            "Evaluate whether opposing intentions, needs, beliefs, or loyalties "
            "create meaningful narrative pressure, a difficult choice, or a credible "
            "risk of loss. The represented sentence pattern, rhythm, punctuation, and "
            "tone should be capable of conveying the appropriate suspense, urgency, "
            "calm, or emphasis when the narrative element is realized as prose."
        ),
        "exclusion": (
            "Do not reward the mere presence of a conflict or contradiction "
            "relationship. The conflict must matter to the characters and create a "
            "consequential dilemma, cost, or risk; generic sentence variation alone "
            "does not deepen the conflict."
        ),
    },
    "emotional_credibility": {
        "title": "Emotional credibility",
        "definition": (
            "Evaluate whether a character's emotional state and emotional change are "
            "believable, proportionate to represented events, and meaningfully "
            "connected to the character's decisions or behavior. The represented tone, "
            "emotional temperature, diction, sensory focus, and imagery should embody "
            "that emotion consistently rather than merely name it."
        ),
        "exclusion": (
            "Do not reward the mere presence of an Emotion node or HAS_EMOTION "
            "relationship. The emotion must be supported by the narrative situation "
            "and affect the character or story in a credible way; decorative emotional "
            "or sensory detail alone is insufficient."
        ),
    },
    "relational_subtext": {
        "title": "Relational subtext",
        "definition": (
            "Evaluate whether relationships between characters contain meaningful "
            "layers such as unspoken tension, conflicting intentions, ambiguity, "
            "mistrust, dependency, power imbalance, concealed affection, or changing "
            "loyalty. A distinctive and consistent writer voice—including diction, "
            "rhythm, tone, self-disclosure, and what remains unsaid—should help encode "
            "those relational layers."
        ),
        "exclusion": (
            "Do not reward the mere addition of relationship nodes or edges. The "
            "relational subtext must be supported by actual actions, knowledge, "
            "dialogue functions, or changes represented in the graph; merely filling "
            "style properties does not create subtext or a distinctive voice."
        ),
    },
    "thematic_resonance": {
        "title": "Thematic resonance",
        "definition": (
            "Evaluate whether the local narrative element meaningfully develops or "
            "complicates a theme through character choice, conflict, emotion, "
            "consequence, revelation, or recurring imagery. The represented figurative "
            "language, visual or auditory motifs, and sensory details should reinforce "
            "the theme and suit the writer, situation, and narrative function."
        ),
        "exclusion": (
            "Do not reward the mere presence of a Theme, Motif, SYMBOLIZES, or "
            "INTENSIFIES element. The thematic connection must contribute "
            "interpretable meaning rather than function as a decorative label. Do not "
            "force metaphor, symbolism, or sensory detail into every narrative element "
            "when it "
            "would weaken voice, urgency, or plausibility."
        ),
    },
}


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer of at least 1")
    return value


def validate_target_node_types(node_types: Sequence[str]) -> tuple[str, ...]:
    if isinstance(node_types, (str, bytes)):
        raise ValueError("target_node_types must be a non-empty sequence of unique types")
    result = tuple(node_types)
    if not result or any(not isinstance(item, str) or not item.strip() for item in result):
        raise ValueError("target_node_types must contain non-empty strings")
    if len(set(result)) != len(result):
        raise ValueError("target_node_types must not contain duplicates")
    allowed = set(extract_schema_contract()["allowed_node_types"]) - {"NarrativeNode"}
    unknown = set(result) - allowed
    if unknown:
        raise ValueError(f"Unknown target node types: {sorted(unknown)!r}")
    return result


def _project_local_context(context: dict[str, Any]) -> dict[str, Any]:
    """Select schema-declared fields without per-node-type prompt branches."""
    contract = extract_schema_contract()

    def properties(node: Mapping[str, Any], *, summarize: bool) -> dict[str, Any]:
        labels = set(node["node_types"])
        allowed = {
            name for item in contract["node_contracts"]
            if set(item["labels"]).issubset(labels)
            for name in item["properties"]
        }
        values = {key: value for key, value in node["properties"].items() if key in allowed}
        return {key: _summarize_context_value(value) for key, value in values.items()} if summarize else values

    focus = context["focus_node"]
    focus["node_types"] = sorted(focus["node_types"])
    focus["properties"] = properties(focus, summarize=False)
    neighbors = []
    for node in context["connected_nodes"]:
        values = properties(node, summarize=True)
        neighbors.append({"id": node["id"], "node_types": sorted(node["node_types"]),
                          "label": values.get("label"), "description": values.get("description", ""),
                          "relevant_properties": {key: value for key, value in values.items()
                                                  if key not in {"id", "graph_id", "label", "description"}}})
    context["connected_nodes"] = sorted(neighbors, key=lambda node: node["id"])
    relation_fields = {item["type"]: set(item["properties"]) for item in contract["relationship_contracts"]}
    for rel in context["relationships"]:
        allowed = relation_fields.get(rel["relationship_type"], set())
        rel["semantic_properties"] = {
            key: _summarize_context_value(value)
            for key, value in rel["semantic_properties"].items()
            if key in allowed and key not in {"id", "graph_id"}
        }
    return context


def _summarize_context_value(value: Any) -> Any:
    if isinstance(value, str):
        return value[:320]
    if isinstance(value, list):
        return [_summarize_context_value(item) for item in value[:20]]
    return value


def semantic_dimensions_as_text() -> str:
    """Return the fixed semantic-quality contract shared by proposer and judge."""

    sections = []
    for index, (dimension_id, specification) in enumerate(
        SEMANTIC_DIMENSIONS.items(), start=1
    ):
        sections.append(
            f"{index}. {specification['title'].upper()} ({dimension_id})\n"
            f"{specification['definition']}\n"
            f"{specification['exclusion']}"
        )
    return "\n\n".join(sections)


LOCAL_CONTEXT_QUERY = """
MATCH (focus:NarrativeNode {graph_id: $graph_id, id: $target_node_id})
CALL (focus) {
  OPTIONAL MATCH (focus)--(neighbor:NarrativeNode {graph_id: $graph_id})
  WHERE neighbor <> focus
  WITH DISTINCT neighbor
  ORDER BY rand()
  LIMIT $max_neighbor_nodes
  RETURN collect(neighbor) AS neighbors
}
CALL (focus, neighbors) {
  UNWIND neighbors AS neighbor
  MATCH (focus)-[rel]-(neighbor)
  WITH DISTINCT focus, rel
  ORDER BY rel.id, type(rel)
  RETURN collect({
    id: rel.id,
    relationship_type: type(rel),
    direction: CASE WHEN startNode(rel) = focus THEN 'OUTGOING' ELSE 'INCOMING' END,
    source_id: startNode(rel).id,
    target_id: endNode(rel).id,
    semantic_properties: properties(rel)
  }) AS relationships
}
RETURN {
  focus_node: {node_types: labels(focus), properties: properties(focus)},
  connected_nodes: [neighbor IN neighbors | {
    id: neighbor.id, node_types: labels(neighbor),
    properties: properties(neighbor)
  }],
  relationships: relationships
} AS local_context
""".strip()


CONTEXT_FINGERPRINT_QUERY = """
MATCH (focus:NarrativeNode {graph_id: $graph_id, id: $target_node_id})
OPTIONAL MATCH (focus)-[rel]-(neighbor:NarrativeNode {graph_id: $graph_id})
WITH focus, rel, neighbor
ORDER BY neighbor.id, rel.id, type(rel)
RETURN properties(focus) AS focus,
       labels(focus) AS node_types,
       collect(CASE WHEN neighbor IS NULL THEN null ELSE {
         id: neighbor.id, node_types: labels(neighbor),
         properties: properties(neighbor),
         relationship_type: type(rel), properties_rel: properties(rel),
         source_id: startNode(rel).id, target_id: endNode(rel).id
       } END) AS neighborhood
""".strip()


GLOBAL_OVERVIEW_QUERY = """
MATCH (letter:Letter:NarrativeNode {graph_id: $graph_id})
WHERE $letter_ids IS NULL OR letter.id IN $letter_ids

CALL (letter) {
  OPTIONAL MATCH (letter)-[rel]-(target {graph_id: $graph_id})
  WHERE type(rel) IN [
    'RESPONDS_TO',
    'BEFORE',
    'AFTER',
    'CAUSES',
    'CHANGES',
    'REVEALS',
    'HIDES',
    'CONTRADICTS',
    'INTENSIFIES',
    'PROVOKES'
  ]
  WITH letter, rel, target,
    CASE
      WHEN rel IS NULL THEN null
      WHEN elementId(startNode(rel)) = elementId(letter)
      THEN type(rel) + '->' + coalesce(target.id, target.label, '?')
      ELSE type(rel) + '<-' + coalesce(target.id, target.label, '?')
    END AS key_link
  ORDER BY key_link
  RETURN collect(DISTINCT key_link)[..6] AS key_links
}

WITH letter, key_links
ORDER BY letter.number, letter.id

WITH collect({
  order:
    letter.id +
    ' | number=' + toString(letter.number) +
    ' | act=' + toString(letter.act) +
    ' | phase=' + coalesce(letter.dramatic_phase, ''),
  roles:
    'writer=' + coalesce(letter.writer_id, '') +
    ' | narrator=' + coalesce(letter.narrator_id, '') +
    ' | receiver=' + coalesce(letter.receiver_id, ''),
  purpose:
    left(
      coalesce(letter.narrative_function, '') +
      ' | goal=' + coalesce(letter.goal_id, ''),
      220
    ),
  content:
    left(
      'claim=' + coalesce(letter.key_claim, '') +
      ' | actions=' + reduce(
        summary = '',
        action IN coalesce(letter.narrative_action, []) |
        summary + CASE WHEN summary = '' THEN '' ELSE ', ' END + action
      ),
      260
    ),
  affect:
    left(
      'tone=' + coalesce(letter.tone, '') +
      ' | intended_effect=' + coalesce(letter.intended_effect, '') +
      ' | emotion=' + coalesce(letter.emotion_id, ''),
      220
    ),
  key_links: key_links
}) AS letters

RETURN {
  graph_id: $graph_id,
  letters: letters
} AS compact_graph_overview
""".strip()


PROMPT_TEMPLATE = """You are a constrained narrative-graph improvement agent.

Your goal is to improve the narrative quality of CURRENT TARGET and its direct
neighborhood while preserving consistency with the global story.

Analyze the current node and relationships for:

- missing or weak causal and temporal connections,
- unclear narrative function or motivation,
- inconsistent character knowledge, emotion, or goals,
- redundant nodes or relationships,
- missing consequences, revelations, conflicts, or thematic support.

Propose only the smallest set of high-impact changes.
Explicitly check whether a missing cause, consequence, emotion, goal, revelation,
or connection needs to be represented by a new node or relationship. When the
supplied evidence supports it, propose the schema-valid additions and links
needed to address that structural gap. Choose between updating existing entities
and creating new ones based on narrative benefit; creation is not required.
Do not change unrelated parts of the graph.
Every operation must describe:

1. the weakness it fixes,
2. the expected narrative benefit,
3. the evidence found in LOCAL CONTEXT or GLOBAL GRAPH OVERVIEW.

If the current structure is already coherent and no meaningful improvement is
supported by the provided data, return an empty operations array.

FIXED SEMANTIC DIMENSIONS:
{semantic_dimensions}

Evaluate CURRENT TARGET and its local context against all five semantic
dimensions. Identify the weakest dimensions for which the supplied graph
contains specific evidence. Propose the smallest high-impact changes that
improve one or more of those dimensions. Where a dimension refers to diction,
sentence rhythm, voice, tone, figurative language, or imagery, improve only the
prose-realization plan represented by schema-supported graph properties and
relationships; do not claim to have improved prose that has not yet been generated.

Do not force a change in every dimension.
Do not improve one dimension by weakening another.
Do not treat structural compliance, longer descriptions, paraphrasing, or
additional entities as semantic improvement by themselves.

SCHEMA CONTRACT:
{schema_contract}

Return one coherent narrative change containing at most 10 operations.
Operations may depend on earlier operations in this proposal. Create all new
nodes before creating relationships that reference them, and place any property
updates after creation of the entities they update. Include the complete set of
operations needed for the change; do not leave a new node without its necessary
links or narrative support. If the complete change exceeds the budget, choose a
smaller complete change instead of returning a partial package.
The operations execute in order in one transaction. Structural validation and
literary evaluation assess the resulting graph after the complete package;
individual operations do not need to be independently validatable.

Return only a JSON change proposal.
The JSON object must have exactly these top-level fields:
{{
  "graph_id": "string",
  "round_number": {round_number},
  "target_node_id": "string",
  "operations": [],
  "rationale": "string"
}}
Every item in operations must contain an "operation" field and a "reason" field.
Allowed operation values are: create_node, delete_node, create_relationship,
delete_relationship, set_node_property, and set_relationship_property.
Use an empty operations array when no schema-valid improvement is justified.

CREATION OPERATION FORMAT:

For create_node, use these operation-level fields:
- operation: "create_node"
- labels: the complete label combination from SCHEMA CONTRACT
- properties: all inherited and type-specific required node properties
- reason: the weakness, expected narrative benefit, and supporting graph evidence

For create_relationship, use these operation-level fields:
- operation: "create_relationship"
- source_id: the source node's properties.id
- target_id: the target node's properties.id
- relationship_type: an allowed relationship type from SCHEMA CONTRACT
- properties: all inherited and type-specific required relationship properties
- reason: the weakness, expected narrative benefit, and supporting graph evidence

source_id and target_id must be non-empty strings at the operation level.
Do not place them inside properties or replace them with source/target objects.
Use application-level properties.id values, not Neo4j internal IDs or labels.
Use the current graph_id in creation properties; never use a temporary graph_id.
Use new, non-empty IDs for new entities, unique within their entity kind in the
graph and this proposal. Do not reuse IDs of existing entities for creation.
Relationship endpoints must reference existing nodes in the current graph or
nodes created earlier in this proposal. Do not invent IDs for existing nodes.
Follow property types and required fields in SCHEMA CONTRACT. For narrative
nodes, include graph_id, id, label, type, description, and type-specific required
properties. For relationships, include graph_id, id, label, type, and any
type-specific required properties; properties.type must match relationship_type.
Omit unused optional properties instead of assigning null.
Do not invent labels, relationship types, or property names.

The following operations array illustrates the format, not a required change.
Replace all angle-bracket placeholders with actual values and justify additions
using the supplied graph evidence. Emotion requires intensity in this schema.
[
  {{
    "operation": "create_node",
    "labels": ["NarrativeNode", "Emotion"],
    "properties": {{
      "graph_id": "<current_graph_id>",
      "id": "<new_emotion_id>",
      "label": "Fear of exposure",
      "type": "Emotion",
      "description": "Fear of exposure motivates the character's concealment.",
      "intensity": "high"
    }},
    "reason": "<specific weakness, benefit, and graph evidence>"
  }},
  {{
    "operation": "create_relationship",
    "source_id": "<existing_character_id>",
    "target_id": "<new_emotion_id>",
    "relationship_type": "HAS_EMOTION",
    "properties": {{
      "graph_id": "<current_graph_id>",
      "id": "<new_relationship_id>",
      "label": "Fears exposure",
      "type": "HAS_EMOTION"
    }},
    "reason": "<specific weakness, benefit, and graph evidence>"
  }}
]

Do not modify files.
Do not execute graph mutations.
Do not invent node types, relationship types, or properties.

GLOBAL GRAPH OVERVIEW:
{global_overview}

CURRENT ROUND:
{round_number}

CURRENT TARGET:
{target_node_id}

LOCAL CONTEXT:
{local_context}

LOCAL CONTEXT may be a sampled neighborhood. Missing from this sample does not
mean absent from the graph. Use the supplied node types and shared schema to
interpret CURRENT TARGET; it can be any supported narrative node type.
Neighbor text and lists may be abbreviated.
"""


class GraphEntityNotFoundError(LookupError):
    """Raised when the requested graph entity does not exist."""


class InvalidModelResponseError(ValueError):
    """Raised when model does not return a JSON object."""


class ProposalValidationError(ValueError):
    """Raised when an LLM operation is unsafe or violates the graph schema."""


@dataclass(frozen=True)
class GraphCopyResult:
    """Counts and identifiers for one complete temporary graph copy."""

    source_graph_id: str
    temporary_graph_id: str
    node_count: int
    relationship_count: int


@dataclass(frozen=True)
class GraphPromotionResult:
    """Counts for an accepted temporary graph promoted to the source namespace."""

    source_graph_id: str
    temporary_graph_id: str
    node_count: int
    relationship_count: int
    source_node_count: int = 0
    source_relationship_count: int = 0


@dataclass(frozen=True)
class AppliedOperation:
    """Observable result of one operation applied inside a write transaction."""

    index: int
    operation: str
    affected_count: int


@dataclass(frozen=True)
class ValidationRuleResult:
    """Violations returned by one live Cypher validation rule."""

    rule_id: str
    rule_type: str
    title: str
    violations: tuple[dict[str, Any], ...]

    @property
    def violation_count(self) -> int:
        return len(self.violations)

    @property
    def passed(self) -> bool:
        return not self.violations


@dataclass(frozen=True)
class ValidationReport:
    """Results from executing every configured rule for one temporary graph."""

    graph_id: str
    results: tuple[ValidationRuleResult, ...]

    @property
    def rule_count(self) -> int:
        return len(self.results)

    @property
    def total_violation_count(self) -> int:
        return sum(item.violation_count for item in self.results)

    @property
    def passed(self) -> bool:
        return self.total_violation_count == 0


@dataclass(frozen=True)
class Neo4jConfig:
    """Project-wide Neo4j and model settings loaded from local config."""

    uri: str
    username: str
    password: str = field(repr=False)
    database: str
    graph_id: str
    model: str
    reasoning_effort: str
    max_neighbor_nodes: int = DEFAULT_MAX_NEIGHBOR_NODES
    letter_count: int = DEFAULT_LETTER_COUNT
    max_rounds: int = 3
    inactivity_patience: int = 2

    @property
    def temporary_graph_id(self) -> str:
        """Return the isolated trial namespace for the configured graph."""

        return f"{self.graph_id}_temp"

    @classmethod
    def from_json(cls, path: Path = DEFAULT_CONFIG_PATH) -> "Neo4jConfig":
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            graph_id = raw["graph_id"]
            if not isinstance(graph_id, str) or not GRAPH_ID_PATTERN.fullmatch(
                graph_id
            ):
                raise ValueError(
                    "graph_id must start with an English letter and contain "
                    "only English letters, digits, underscores, or hyphens"
                )
            max_neighbors = raw.get("max_neighbor_nodes", DEFAULT_MAX_NEIGHBOR_NODES)
            _positive_integer(max_neighbors, "max_neighbor_nodes")
            run_settings = {
                "letter_count": raw.get("letter_count", DEFAULT_LETTER_COUNT),
                "max_rounds": raw.get("max_rounds", 3),
                "inactivity_patience": raw.get("inactivity_patience", 2),
            }
            for name, value in run_settings.items():
                _positive_integer(value, name)
            return cls(
                uri=raw["uri"],
                username=raw["username"],
                password=raw["password"],
                database=raw["database"],
                graph_id=graph_id,
                model=raw["model"],
                reasoning_effort=raw["reasoning_effort"],
                max_neighbor_nodes=max_neighbors,
                **run_settings,
            )
        except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
            raise ValueError(f"Invalid Neo4j config at {path}: {exc}") from exc


@dataclass(frozen=True)
class NodeImprovementResult:
    """All observable outputs from one independent target-node proposal call."""

    graph_id: str
    target_node_id: str
    round_number: int
    prompt: str
    raw_response: str
    proposal: dict[str, Any]
    target_node_types: tuple[str, ...] = ()
    sampled_neighbor_ids: tuple[str, ...] = ()


class NarrativeGraphRepository:
    """Neo4j boundary for reads and isolated temporary-graph mutations."""

    def __init__(
        self, driver: Any, database: str, graph_id: str,
        max_neighbor_nodes: int = DEFAULT_MAX_NEIGHBOR_NODES,
    ) -> None:
        _positive_integer(max_neighbor_nodes, "max_neighbor_nodes")
        self.max_neighbor_nodes = max_neighbor_nodes
        self._driver = driver
        self._database = database
        self._graph_id = graph_id
        self._temporary_graph_id = f"{graph_id}_temp"

    @classmethod
    def from_config(
        cls,
        config_path: Path = DEFAULT_CONFIG_PATH,
    ) -> "NarrativeGraphRepository":
        config = Neo4jConfig.from_json(config_path)
        truststore.inject_into_ssl()
        driver = GraphDatabase.driver(
            config.uri,
            auth=(config.username, config.password),
        )
        driver.verify_connectivity()
        return cls(
            driver=driver,
            database=config.database,
            graph_id=config.graph_id,
            max_neighbor_nodes=config.max_neighbor_nodes,
        )

    @property
    def graph_id(self) -> str:
        """Return the single source-graph namespace loaded from config."""

        return self._graph_id

    @property
    def temporary_graph_id(self) -> str:
        """Return the temporary namespace derived from the configured graph."""

        return self._temporary_graph_id

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> "NarrativeGraphRepository":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def get_target_nodes(
        self, graph_id: str, target_node_types: Sequence[str],
        target_node_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Discover unique targets; list order defines a stable initial cycle."""
        node_types = validate_target_node_types(target_node_types)
        records, _, _ = self._driver.execute_query(
            """
            MATCH (node:NarrativeNode {graph_id: $graph_id})
            WHERE any(label IN labels(node) WHERE label IN $node_types)
              AND ($node_ids IS NULL OR node.id IN $node_ids)
            RETURN node.id AS id, labels(node) AS node_types
            """,
            parameters_={"graph_id": graph_id, "node_types": list(node_types),
                         "node_ids": list(target_node_ids) if target_node_ids is not None else None},
            database_=self._database, routing_="r",
        )
        targets = {record["id"]: dict(record) for record in records}
        return sorted(targets.values(), key=lambda node: (
            min(node_types.index(label) for label in node["node_types"] if label in node_types),
            node["id"],
        ))

    def get_local_context(
        self, graph_id: str, target_node_id: str,
    ) -> dict[str, Any]:
        records, _, _ = self._driver.execute_query(
            LOCAL_CONTEXT_QUERY,
            parameters_={"graph_id": graph_id, "target_node_id": target_node_id,
                         "max_neighbor_nodes": self.max_neighbor_nodes},
            database_=self._database, routing_="r",
        )
        if not records:
            raise GraphEntityNotFoundError(
                f"Node {target_node_id!r} was not found in graph {graph_id!r}"
            )
        return _project_local_context(dict(records[0]["local_context"]))

    def get_context_fingerprint(self, graph_id: str, target_node_id: str) -> str:
        """Hash the full neighborhood, independent of the random prompt sample."""
        records, _, _ = self._driver.execute_query(
            CONTEXT_FINGERPRINT_QUERY,
            parameters_={"graph_id": graph_id, "target_node_id": target_node_id},
            database_=self._database, routing_="r",
        )
        if not records:
            raise GraphEntityNotFoundError(f"Node {target_node_id!r} was not found")
        data = dict(records[0])
        data["node_types"] = sorted(data["node_types"])
        for neighbor in data["neighborhood"]:
            neighbor["node_types"] = sorted(neighbor["node_types"])
        data["neighborhood"].sort(key=lambda item: json.dumps(item, sort_keys=True, default=str))
        return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    def get_global_overview(
        self,
        graph_id: str,
        letter_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        records, _, _ = self._driver.execute_query(
            GLOBAL_OVERVIEW_QUERY,
            parameters_={
                "graph_id": graph_id,
                "letter_ids": list(letter_ids) if letter_ids is not None else None,
            },
            database_=self._database,
            routing_="r",
        )
        if not records:
            raise GraphEntityNotFoundError(
                f"No overview was returned for graph {graph_id!r}"
            )
        return dict(records[0]["compact_graph_overview"])

    def get_graph_snapshot(self, graph_id: str) -> dict[str, Any]:
        """Return a deterministic, fully materialized snapshot for verification."""

        node_records, _, _ = self._driver.execute_query(
            """
            MATCH (node {graph_id: $graph_id})
            RETURN node.id AS id,
                   labels(node) AS labels,
                   properties(node) AS properties
            """.strip(),
            parameters_={"graph_id": graph_id},
            database_=self._database,
            routing_="r",
        )
        relationship_records, _, _ = self._driver.execute_query(
            """
            MATCH (source {graph_id: $graph_id})
                  -[relationship]->
                  (target {graph_id: $graph_id})
            RETURN relationship.id AS id,
                   type(relationship) AS relationship_type,
                   source.id AS source_id,
                   target.id AS target_id,
                   properties(relationship) AS properties
            """.strip(),
            parameters_={"graph_id": graph_id},
            database_=self._database,
            routing_="r",
        )

        nodes = [
            {
                "id": record["id"],
                "labels": sorted(record["labels"]),
                "properties": dict(record["properties"]),
            }
            for record in node_records
        ]
        relationships = [
            {
                "id": record["id"],
                "relationship_type": record["relationship_type"],
                "source_id": record["source_id"],
                "target_id": record["target_id"],
                "properties": dict(record["properties"]),
            }
            for record in relationship_records
        ]
        nodes.sort(key=lambda item: (str(item["id"]), item["labels"]))
        relationships.sort(
            key=lambda item: (
                str(item["id"]),
                item["relationship_type"],
                str(item["source_id"]),
                str(item["target_id"]),
            )
        )
        return {"nodes": nodes, "relationships": relationships}

    def create_temporary_graph(
        self,
    ) -> GraphCopyResult:
        """Replace the configured temp graph with a copy of the source graph."""

        source_graph_id = self._graph_id
        temporary_graph_id = self._temporary_graph_id
        existing_snapshot = self.get_graph_snapshot(temporary_graph_id)
        if existing_snapshot["nodes"]:
            self.delete_temporary_graph()

        def clone(transaction: Any) -> tuple[int, int]:
            existing = transaction.run(
                "MATCH (node {graph_id: $graph_id}) RETURN count(node) AS count",
                graph_id=temporary_graph_id,
            ).single(strict=True)["count"]
            if existing:
                raise ValueError(
                    f"Temporary graph {temporary_graph_id!r} already exists"
                )

            node_count = transaction.run(
                """
                MATCH (source {graph_id: $source_graph_id})
                CREATE (copy:$(labels(source)))
                SET copy = source {
                  .*,
                  graph_id: $temporary_graph_id
                }
                RETURN count(copy) AS count
                """.strip(),
                source_graph_id=source_graph_id,
                temporary_graph_id=temporary_graph_id,
            ).single(strict=True)["count"]
            if node_count == 0:
                raise GraphEntityNotFoundError(
                    f"Source graph {source_graph_id!r} has no nodes"
                )

            relationship_count = transaction.run(
                """
                MATCH (source_start {graph_id: $source_graph_id})
                      -[source_relationship]->
                      (source_end {graph_id: $source_graph_id})
                MATCH (copy_start {
                  graph_id: $temporary_graph_id,
                  id: source_start.id
                })
                MATCH (copy_end {
                  graph_id: $temporary_graph_id,
                  id: source_end.id
                })
                CREATE (copy_start)
                  -[copy_relationship:$(type(source_relationship))]->
                  (copy_end)
                SET copy_relationship = source_relationship {
                  .*,
                  graph_id: $temporary_graph_id
                }
                RETURN count(copy_relationship) AS count
                """.strip(),
                source_graph_id=source_graph_id,
                temporary_graph_id=temporary_graph_id,
            ).single(strict=True)["count"]
            return node_count, relationship_count

        with self._driver.session(database=self._database) as session:
            node_count, relationship_count = session.execute_write(clone)

        return GraphCopyResult(
            source_graph_id=source_graph_id,
            temporary_graph_id=temporary_graph_id,
            node_count=node_count,
            relationship_count=relationship_count,
        )

    def clear_temporary_graph(self) -> None:
        """Clear temporary nodes with one query, including when none exist."""
        self._driver.execute_query(
            "MATCH (n {graph_id: $temporary_graph_id}) DETACH DELETE n",
            parameters_={"temporary_graph_id": self._temporary_graph_id},
            database_=self._database,
            routing_="w",
        )

    def delete_temporary_graph(
        self,
    ) -> GraphCopyResult:
        """Delete the configured temporary graph and all of its relationships."""

        temporary_graph_id = self._temporary_graph_id
        snapshot = self.get_graph_snapshot(temporary_graph_id)
        self._driver.execute_query(
            "MATCH (node {graph_id: $graph_id}) DETACH DELETE node",
            parameters_={"graph_id": temporary_graph_id},
            database_=self._database,
            routing_="w",
        )
        return GraphCopyResult(
            source_graph_id=self._graph_id,
            temporary_graph_id=temporary_graph_id,
            node_count=len(snapshot["nodes"]),
            relationship_count=len(snapshot["relationships"]),
        )

    def promote_temporary_graph(
        self,
        *,
        expected_source_snapshot: Mapping[str, Any] | None = None,
    ) -> GraphPromotionResult:
        """Atomically replace the source with an accepted temporary graph.

        ``expected_source_snapshot`` is an optimistic concurrency guard.  It
        prevents a proposal judged against one source state from overwriting a
        source graph that changed while the model calls were running.
        """

        source_graph_id = self._graph_id
        temporary_graph_id = self._temporary_graph_id
        if (
            expected_source_snapshot is not None
            and self.get_graph_snapshot(source_graph_id)
            != dict(expected_source_snapshot)
        ):
            raise RuntimeError(
                "Source graph changed before temporary graph promotion"
            )
        temporary = self.get_graph_snapshot(temporary_graph_id)
        if not temporary["nodes"]:
            raise GraphEntityNotFoundError(
                f"Temporary graph {temporary_graph_id!r} has no nodes to promote"
            )

        def promote(transaction: Any) -> tuple[int, int, int, int]:
            counts = transaction.run(
                """
                CALL () {
                  MATCH (source {graph_id: $source_graph_id})
                  OPTIONAL MATCH (source)-[source_relationship {
                    graph_id: $source_graph_id
                  }]->()
                  RETURN count(DISTINCT source) AS source_node_count,
                         count(DISTINCT source_relationship) AS source_relationship_count
                }
                CALL () {
                  MATCH (node {graph_id: $temporary_graph_id})
                  OPTIONAL MATCH (node)-[relationship {
                    graph_id: $temporary_graph_id
                  }]->()
                  RETURN count(DISTINCT node) AS node_count,
                         count(DISTINCT relationship) AS relationship_count
                }
                RETURN source_node_count, source_relationship_count,
                       node_count, relationship_count
                """.strip(),
                source_graph_id=source_graph_id,
                temporary_graph_id=temporary_graph_id,
            ).single(strict=True)
            if counts["node_count"] == 0:
                raise GraphEntityNotFoundError(
                    f"Temporary graph {temporary_graph_id!r} disappeared before promotion"
                )

            transaction.run(
                "MATCH (node {graph_id: $source_graph_id}) DETACH DELETE node",
                source_graph_id=source_graph_id,
            ).consume()
            transaction.run(
                """
                MATCH ()-[relationship {graph_id: $temporary_graph_id}]->()
                SET relationship.graph_id = $source_graph_id
                """.strip(),
                source_graph_id=source_graph_id,
                temporary_graph_id=temporary_graph_id,
            ).consume()
            transaction.run(
                """
                MATCH (node {graph_id: $temporary_graph_id})
                SET node.graph_id = $source_graph_id
                """.strip(),
                source_graph_id=source_graph_id,
                temporary_graph_id=temporary_graph_id,
            ).consume()
            return (counts["node_count"], counts["relationship_count"],
                    counts["source_node_count"], counts["source_relationship_count"])

        with self._driver.session(database=self._database) as session:
            node_count, relationship_count, source_node_count, source_relationship_count = session.execute_write(promote)

        return GraphPromotionResult(
            source_graph_id=source_graph_id,
            temporary_graph_id=temporary_graph_id,
            node_count=node_count,
            relationship_count=relationship_count,
            source_node_count=source_node_count,
            source_relationship_count=source_relationship_count,
        )

    def apply_proposal(
        self,
        proposal: Mapping[str, Any],
        schema_path: Path = DEFAULT_SCHEMA_PATH,
    ) -> tuple[AppliedOperation, ...]:
        """Validate and atomically apply an LLM proposal to a temporary graph."""

        temporary_graph_id = self._temporary_graph_id
        source_graph_id = proposal.get("graph_id")
        if not isinstance(source_graph_id, str) or not source_graph_id:
            raise ProposalValidationError("Proposal graph_id must be a string")
        if source_graph_id != self._graph_id:
            raise ProposalValidationError(
                "Proposal graph_id does not match the configured graph_id"
            )

        operations = proposal.get("operations")
        if not isinstance(operations, list):
            raise ProposalValidationError("Proposal operations must be a list")

        schema = _proposal_schema(schema_path)

        def apply_all(transaction: Any) -> tuple[AppliedOperation, ...]:
            applied = []
            for index, operation in enumerate(operations):
                if not isinstance(operation, Mapping):
                    raise ProposalValidationError(
                        f"Operation {index} must be an object"
                    )
                operation_name = operation.get("operation")
                if operation_name not in SUPPORTED_PROPOSAL_OPERATIONS:
                    raise ProposalValidationError(
                        f"Unsupported operation at index {index}: "
                        f"{operation_name!r}"
                    )
                reason = operation.get("reason")
                if not isinstance(reason, str) or not reason.strip():
                    raise ProposalValidationError(
                        f"Operation {index} must include a non-empty reason"
                    )
                affected_count = _apply_proposal_operation(
                    transaction=transaction,
                    operation=operation,
                    operation_name=operation_name,
                    temporary_graph_id=temporary_graph_id,
                    source_graph_id=source_graph_id,
                    schema=schema,
                )
                applied.append(
                    AppliedOperation(
                        index=index,
                        operation=operation_name,
                        affected_count=affected_count,
                    )
                )
            return tuple(applied)

        with self._driver.session(database=self._database) as session:
            return session.execute_write(apply_all)

    def validate_graph(
        self,
        graph_id: str,
        rules_path: Path = DEFAULT_VALIDATION_RULES_PATH,
        *,
        query_observer: Callable[[dict[str, Any]], None] | None = None,
    ) -> ValidationReport:
        """Execute every configured Cypher rule for the requested graph."""

        if not isinstance(graph_id, str) or not graph_id.strip():
            raise ValueError("graph_id must be a non-empty string")
        if not self.get_graph_snapshot(graph_id)["nodes"]:
            raise GraphEntityNotFoundError(
                f"Graph {graph_id!r} has no nodes to validate"
            )
        rules = _load_validation_rules(rules_path)
        results = []
        for sequence, rule in enumerate(rules, start=1):
            query = rule["cypher_query"].strip().rstrip(";")
            scoped_query = (
                "CALL () {\n"
                + query
                + "\n}\n"
                + "WITH *\n"
                + "WHERE graph_id = $graph_id\n"
                + "RETURN *"
            )
            query_log = {
                "started_at_utc": utc_now(),
                "query_sequence": sequence, "query_id": rule["id"],
                "query_title": rule["title"], "query_type": rule["type"],
            }
            try:
                records, _, _ = self._driver.execute_query(
                    scoped_query,
                    parameters_={"graph_id": graph_id},
                    database_=self._database,
                    routing_="r",
                )
                violations = tuple(dict(record) for record in records)
                if any(item.get("graph_id") != graph_id for item in violations):
                    raise RuntimeError(
                        f"Rule {rule['id']} returned another graph's data"
                    )
            except Exception as exc:
                if query_observer is not None:
                    query_observer({**query_log, "query_status": "error",
                                    "error_message": f"{type(exc).__name__}: {exc}"})
                raise
            if query_observer is not None:
                query_observer({
                    **query_log,
                    "query_status": "failed" if violations else "success",
                    "violation_Query_count": len(violations),
                    "violation_summary": json.dumps(violations, ensure_ascii=False, default=str) if violations else "",
                })
            results.append(
                ValidationRuleResult(
                    rule_id=rule["id"],
                    rule_type=rule["type"],
                    title=rule["title"],
                    violations=violations,
                )
            )
        return ValidationReport(
            graph_id=graph_id,
            results=tuple(results),
        )

def _proposal_schema(schema_path: Path) -> dict[str, Any]:
    contract = extract_schema_contract(schema_path)
    common_node_properties = {
        "graph_id",
        "id",
        "label",
        "type",
        "description",
    }
    node_contracts = {}
    node_required = {}
    for item in contract["node_contracts"]:
        labels = frozenset(item["labels"])
        properties = set(item["properties"])
        node_contracts[labels] = properties
        node_required[labels] = {
            name
            for name, specification in item["properties"].items()
            if specification["mandatory"]
        }

    relationship_contracts = {}
    relationship_required = {}
    for item in contract["relationship_contracts"]:
        relationship_type = item["type"]
        relationship_contracts[relationship_type] = set(item["properties"])
        relationship_required[relationship_type] = {
            name
            for name, specification in item["properties"].items()
            if specification["mandatory"]
        }

    # Every NarrativeNode and every relationship inherit these schema fields.
    for labels, properties in node_contracts.items():
        if "NarrativeNode" in labels:
            properties.update(common_node_properties)
            node_required[labels].update(common_node_properties)
    common_relationship_properties = {"graph_id", "id", "label", "type"}
    for relationship_type, properties in relationship_contracts.items():
        properties.update(common_relationship_properties)
        relationship_required[relationship_type].update(
            common_relationship_properties
        )

    return {
        "allowed_labels": set(contract["allowed_node_types"]),
        "allowed_relationship_types": set(
            contract["allowed_relationship_types"]
        ),
        "node_contracts": node_contracts,
        "node_required": node_required,
        "relationship_contracts": relationship_contracts,
        "relationship_required": relationship_required,
    }


def _load_validation_rules(rules_path: Path) -> list[dict[str, Any]]:
    try:
        document = json.loads(rules_path.read_text(encoding="utf-8"))
        rules = document["rules"]
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        raise ValueError(
            f"Invalid validation rules file at {rules_path}: {exc}"
        ) from exc
    if not isinstance(rules, list) or not rules:
        raise ValueError("Validation rules must be a non-empty list")
    required_fields = {"id", "type", "title", "cypher_query"}
    for index, rule in enumerate(rules):
        if not isinstance(rule, dict) or not required_fields.issubset(rule):
            raise ValueError(f"Invalid validation rule at index {index}")
    return rules


def _single_record(transaction: Any, query: str, **parameters: Any) -> Any:
    record = transaction.run(query, **parameters).single()
    if record is None:
        raise ProposalValidationError("Operation target was not found")
    return record


def _assert_exactly_one(affected_count: int, target: str) -> int:
    if affected_count != 1:
        raise ProposalValidationError(
            f"Expected exactly one {target}, found {affected_count}"
        )
    return affected_count


def _operation_identifier(operation: Mapping[str, Any], key: str) -> str:
    value = operation.get(key)
    if not isinstance(value, str) or not value:
        raise ProposalValidationError(f"{key} must be a non-empty string")
    return value


def _node_contract_for_labels(
    labels: Sequence[str],
    schema: Mapping[str, Any],
) -> tuple[set[str], set[str]]:
    label_set = frozenset(labels)
    if not label_set or not label_set.issubset(schema["allowed_labels"]):
        raise ProposalValidationError(
            f"Unsupported node labels: {sorted(label_set)!r}"
        )
    properties = schema["node_contracts"].get(label_set)
    if properties is None:
        raise ProposalValidationError(
            f"No schema contract for labels: {sorted(label_set)!r}"
        )
    return properties, schema["node_required"][label_set]


def _relationship_contract(
    relationship_type: str,
    schema: Mapping[str, Any],
) -> tuple[set[str], set[str]]:
    if relationship_type not in schema["allowed_relationship_types"]:
        raise ProposalValidationError(
            f"Unsupported relationship type: {relationship_type!r}"
        )
    return (
        schema["relationship_contracts"][relationship_type],
        schema["relationship_required"][relationship_type],
    )


def _validate_properties(
    properties: Mapping[str, Any],
    allowed: set[str],
    required: set[str],
    target: str,
) -> None:
    unsupported = set(properties) - allowed
    if unsupported:
        raise ProposalValidationError(
            f"Unsupported {target} properties: {sorted(unsupported)!r}"
        )
    missing = required - set(properties)
    if missing:
        raise ProposalValidationError(
            f"Missing mandatory {target} properties: {sorted(missing)!r}"
        )
    null_values = sorted(
        name for name, value in properties.items() if value is None
    )
    if null_values:
        raise ProposalValidationError(
            f"Null {target} properties are not allowed: {null_values!r}"
        )


def _cypher_identifier(value: str) -> str:
    return "`" + value.replace("`", "``") + "`"


def _created_node(operation: Mapping[str, Any]) -> tuple[list[str], dict[str, Any]]:
    node = operation.get("node", {})
    if node is None:
        node = {}
    if not isinstance(node, Mapping):
        raise ProposalValidationError("create_node node must be an object")
    labels = node.get("labels", operation.get("labels"))
    if labels is None:
        node_type = node.get("node_type", operation.get("node_type"))
        if isinstance(node_type, str) and node_type:
            labels = ["NarrativeNode", node_type]
    if isinstance(labels, str):
        labels = [labels]
    if not isinstance(labels, list) or not all(
        isinstance(label, str) and label for label in labels
    ):
        raise ProposalValidationError("create_node labels must be strings")
    properties = node.get("properties", operation.get("properties"))
    if not isinstance(properties, Mapping):
        raise ProposalValidationError(
            "create_node properties must be an object"
        )
    return list(dict.fromkeys(labels)), dict(properties)


def _created_relationship(
    operation: Mapping[str, Any],
) -> tuple[str, str, str, dict[str, Any]]:
    relationship = operation.get("relationship", {})
    if relationship is None:
        relationship = {}
    if not isinstance(relationship, Mapping):
        raise ProposalValidationError(
            "create_relationship relationship must be an object"
        )
    relationship_type = operation.get("relationship_type")
    if relationship_type is None:
        relationship_type = relationship.get("relationship_type")
    if relationship_type is None:
        relationship_type = relationship.get("type")
    if not isinstance(relationship_type, str) or not relationship_type:
        raise ProposalValidationError(
            "create_relationship requires relationship_type"
        )
    properties = operation.get("properties")
    if properties is None:
        nested_properties = relationship.get("properties")
        if nested_properties is not None:
            properties = nested_properties
        else:
            properties = dict(relationship)
            properties.pop("relationship_type", None)
            properties.pop("properties", None)
    if not isinstance(properties, Mapping):
        raise ProposalValidationError(
            "create_relationship properties must be an object"
        )
    return (
        _operation_identifier(operation, "source_id"),
        _operation_identifier(operation, "target_id"),
        relationship_type,
        dict(properties),
    )


def _apply_proposal_operation(
    *,
    transaction: Any,
    operation: Mapping[str, Any],
    operation_name: str,
    temporary_graph_id: str,
    source_graph_id: str,
    schema: Mapping[str, Any],
) -> int:
    if operation_name == "create_node":
        labels, properties = _created_node(operation)
        allowed, required = _node_contract_for_labels(labels, schema)
        if properties.get("graph_id") not in (None, source_graph_id):
            raise ProposalValidationError(
                "create_node graph_id does not match the proposal source"
            )
        properties["graph_id"] = temporary_graph_id
        _validate_properties(properties, allowed, required, "node")
        labels_cypher = ":".join(_cypher_identifier(item) for item in labels)
        record = _single_record(
            transaction,
            f"""
            OPTIONAL MATCH (existing {{
              graph_id: $graph_id,
              id: $node_id
            }})
            WITH existing
            WHERE existing IS NULL
            CREATE (node:{labels_cypher})
            SET node = $properties
            RETURN count(node) AS affected
            """.strip(),
            graph_id=temporary_graph_id,
            node_id=properties["id"],
            properties=properties,
        )
        return _assert_exactly_one(record["affected"], "created node")

    if operation_name == "delete_node":
        node_id = _operation_identifier(operation, "node_id")
        count = _single_record(
            transaction,
            """
            MATCH (node {graph_id: $graph_id, id: $node_id})
            RETURN count(node) AS affected
            """.strip(),
            graph_id=temporary_graph_id,
            node_id=node_id,
        )["affected"]
        _assert_exactly_one(count, "node to delete")
        summary = transaction.run(
            """
            MATCH (node {graph_id: $graph_id, id: $node_id})
            DETACH DELETE node
            """.strip(),
            graph_id=temporary_graph_id,
            node_id=node_id,
        ).consume()
        return _assert_exactly_one(
            summary.counters.nodes_deleted,
            "deleted node",
        )

    if operation_name == "create_relationship":
        source_id, target_id, relationship_type, properties = (
            _created_relationship(operation)
        )
        allowed, required = _relationship_contract(
            relationship_type,
            schema,
        )
        if properties.get("graph_id") not in (None, source_graph_id):
            raise ProposalValidationError(
                "create_relationship graph_id does not match proposal source"
            )
        if properties.get("type") not in (None, relationship_type):
            raise ProposalValidationError(
                "Relationship type property disagrees with its Cypher type"
            )
        properties["graph_id"] = temporary_graph_id
        properties["type"] = relationship_type
        _validate_properties(
            properties,
            allowed,
            required,
            "relationship",
        )
        relationship_type_cypher = _cypher_identifier(relationship_type)
        record = _single_record(
            transaction,
            f"""
            MATCH (source {{graph_id: $graph_id, id: $source_id}})
            MATCH (target {{graph_id: $graph_id, id: $target_id}})
            WHERE NOT EXISTS {{
              MATCH ()-[existing {{
                graph_id: $graph_id,
                id: $relationship_id
              }}]->()
            }}
            CREATE (source)-[relationship:{relationship_type_cypher}]->(target)
            SET relationship = $properties
            RETURN count(relationship) AS affected
            """.strip(),
            graph_id=temporary_graph_id,
            source_id=source_id,
            target_id=target_id,
            relationship_id=properties["id"],
            properties=properties,
        )
        return _assert_exactly_one(
            record["affected"],
            "created relationship",
        )

    if operation_name == "delete_relationship":
        relationship_id = _operation_identifier(
            operation,
            "relationship_id",
        )
        count = _single_record(
            transaction,
            """
            MATCH ()-[relationship {
              graph_id: $graph_id,
              id: $relationship_id
            }]->()
            RETURN count(relationship) AS affected
            """.strip(),
            graph_id=temporary_graph_id,
            relationship_id=relationship_id,
        )["affected"]
        _assert_exactly_one(count, "relationship to delete")
        summary = transaction.run(
            """
            MATCH ()-[relationship {
              graph_id: $graph_id,
              id: $relationship_id
            }]->()
            DELETE relationship
            """.strip(),
            graph_id=temporary_graph_id,
            relationship_id=relationship_id,
        ).consume()
        return _assert_exactly_one(
            summary.counters.relationships_deleted,
            "deleted relationship",
        )

    if operation_name == "set_node_property":
        node_id = _operation_identifier(operation, "node_id")
        property_name = _operation_identifier(operation, "property")
        if "value" not in operation or operation["value"] is None:
            raise ProposalValidationError(
                "set_node_property requires a non-null value"
            )
        record = _single_record(
            transaction,
            """
            MATCH (node {graph_id: $graph_id, id: $node_id})
            RETURN labels(node) AS labels
            """.strip(),
            graph_id=temporary_graph_id,
            node_id=node_id,
        )
        allowed, _ = _node_contract_for_labels(record["labels"], schema)
        if property_name not in allowed or property_name == "graph_id":
            raise ProposalValidationError(
                f"Property {property_name!r} cannot be set on this node"
            )
        affected = _single_record(
            transaction,
            """
            MATCH (node {graph_id: $graph_id, id: $node_id})
            SET node[$property] = $value
            RETURN count(node) AS affected
            """.strip(),
            graph_id=temporary_graph_id,
            node_id=node_id,
            property=property_name,
            value=operation["value"],
        )["affected"]
        return _assert_exactly_one(affected, "updated node")

    relationship_id = _operation_identifier(operation, "relationship_id")
    property_name = _operation_identifier(operation, "property")
    if "value" not in operation or operation["value"] is None:
        raise ProposalValidationError(
            "set_relationship_property requires a non-null value"
        )
    record = _single_record(
        transaction,
        """
        MATCH ()-[relationship {
          graph_id: $graph_id,
          id: $relationship_id
        }]->()
        RETURN type(relationship) AS relationship_type
        """.strip(),
        graph_id=temporary_graph_id,
        relationship_id=relationship_id,
    )
    allowed, _ = _relationship_contract(record["relationship_type"], schema)
    if property_name not in allowed or property_name == "graph_id":
        raise ProposalValidationError(
            f"Property {property_name!r} cannot be set on this relationship"
        )
    affected = _single_record(
        transaction,
        """
        MATCH ()-[relationship {
          graph_id: $graph_id,
          id: $relationship_id
        }]->()
        SET relationship[$property] = $value
        RETURN count(relationship) AS affected
        """.strip(),
        graph_id=temporary_graph_id,
        relationship_id=relationship_id,
        property=property_name,
        value=operation["value"],
    )["affected"]
    return _assert_exactly_one(affected, "updated relationship")


def extract_schema_contract(
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> dict[str, Any]:
    """Extract only LLM-relevant constraints from the exported Neo4j schema."""

    try:
        document = json.loads(schema_path.read_text(encoding="utf-8"))
        schema = document["schema"]
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        raise ValueError(f"Invalid schema file at {schema_path}: {exc}") from exc

    node_contracts: dict[tuple[str, ...], dict[str, Any]] = {}
    for item in schema["node_properties"]:
        labels = tuple(item["nodeLabels"])
        contract = node_contracts.setdefault(
            labels,
            {"labels": list(labels), "properties": {}},
        )
        contract["properties"][item["propertyName"]] = {
            "types": item["propertyTypes"],
            "mandatory": item["mandatory"],
        }

    relationship_contracts: dict[str, dict[str, Any]] = {}
    for item in schema["relationship_properties"]:
        relationship_type = item["relType"].strip(":`")
        contract = relationship_contracts.setdefault(
            relationship_type,
            {"type": relationship_type, "properties": {}},
        )
        contract["properties"][item["propertyName"]] = {
            "types": item["propertyTypes"],
            "mandatory": item["mandatory"],
        }

    constraints = [
        {
            "name": item["name"],
            "type": item["type"],
            "entity_type": item["entityType"],
            "labels_or_types": item["labelsOrTypes"],
            "properties": item["properties"],
        }
        for item in schema.get("constraints", [])
    ]

    return {
        "source": schema_path.name,
        "source_exported_at_utc": document.get("exported_at_utc"),
        "invariants": [
            "Use only allowed_node_types.",
            "Use only allowed_relationship_types.",
            "Use only properties declared for the selected node or relationship type.",
            "Include every mandatory property when proposing a new entity.",
            "Preserve the graph_id of the graph being improved.",
            "Do not apply changes; return proposals only.",
        ],
        "allowed_node_types": sorted(
            item["label"] for item in schema["labels"]
        ),
        "allowed_relationship_types": sorted(
            item["relationshipType"]
            for item in schema["relationship_types"]
        ),
        "node_contracts": sorted(
            node_contracts.values(), key=lambda item: item["labels"]
        ),
        "relationship_contracts": sorted(
            relationship_contracts.values(), key=lambda item: item["type"]
        ),
        "constraints": constraints,
    }


_PROMPT_TYPE_ALIASES = {
    "BOOLEAN NOT NULL": "bool",
    "INTEGER NOT NULL": "int",
    "LIST<NOTHING> NOT NULL": "list[str]",
    "LIST<STRING NOT NULL> NOT NULL": "list[str]",
    "STRING NOT NULL": "str",
}


def _shared_properties(
    contracts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Return property specifications shared identically by every contract."""

    if not contracts:
        return {}

    property_maps = [contract["properties"] for contract in contracts]
    shared_names = set(property_maps[0])
    for properties in property_maps[1:]:
        shared_names.intersection_update(properties)

    return {
        name: property_maps[0][name]
        for name in sorted(shared_names)
        if all(
            properties[name] == property_maps[0][name]
            for properties in property_maps[1:]
        )
    }


def _compact_property_spec(specification: Mapping[str, Any]) -> str:
    """Encode requiredness and value types without verbose repeated JSON."""

    marker = "!" if specification["mandatory"] else "?"
    compact_types = []
    for property_type in specification["types"]:
        compact_type = _PROMPT_TYPE_ALIASES.get(
            property_type,
            property_type.removesuffix(" NOT NULL"),
        )
        if compact_type not in compact_types:
            compact_types.append(compact_type)
    return marker + "|".join(compact_types)


def compact_schema_contract(
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Compact a full schema contract while preserving its LLM constraints."""

    node_contracts = contract["node_contracts"]
    narrative_node_contracts = [
        item for item in node_contracts if "NarrativeNode" in item["labels"]
    ]
    common_node_properties = _shared_properties(narrative_node_contracts)

    relationship_contracts = contract["relationship_contracts"]
    common_relationship_properties = _shared_properties(
        relationship_contracts
    )

    compact_nodes = {}
    for item in node_contracts:
        inherited_properties = (
            common_node_properties
            if "NarrativeNode" in item["labels"]
            else {}
        )
        contract_name = "+".join(item["labels"])
        compact_nodes[contract_name] = {
            name: _compact_property_spec(specification)
            for name, specification in item["properties"].items()
            if name not in inherited_properties
        }

    compact_relationships = {
        item["type"]: {
            name: _compact_property_spec(specification)
            for name, specification in item["properties"].items()
            if name not in common_relationship_properties
        }
        for item in relationship_contracts
    }

    return {
        "source": contract["source"],
        "notation": {
            "!": "required property; value must be non-null",
            "?": "optional property; value must be non-null when present",
            "bool": "boolean",
            "int": "integer",
            "list[str]": "list of strings; an empty list is valid",
            "str": "string",
            "inheritance": [
                "Every contract containing NarrativeNode inherits "
                "common_narrative_node_properties.",
                "Every relationship contract inherits "
                "common_relationship_properties.",
            ],
        },
        "invariants": contract["invariants"],
        "allowed_node_types": contract["allowed_node_types"],
        "allowed_relationship_types": contract[
            "allowed_relationship_types"
        ],
        "common_narrative_node_properties": {
            name: _compact_property_spec(specification)
            for name, specification in common_node_properties.items()
        },
        "node_contracts": compact_nodes,
        "common_relationship_properties": {
            name: _compact_property_spec(specification)
            for name, specification in common_relationship_properties.items()
        },
        "relationship_contracts": compact_relationships,
        "constraints": contract["constraints"],
    }


def schema_contract_as_text(
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> str:
    """Return a compact, stable JSON contract suitable for the prompt."""

    full_contract = extract_schema_contract(schema_path)
    return json.dumps(
        compact_schema_contract(full_contract),
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


def build_improvement_prompt(
    *,
    schema_contract: str | Mapping[str, Any],
    global_overview: Mapping[str, Any],
    round_number: int,
    target_node_id: str,
    local_context: Mapping[str, Any],
) -> str:
    """Build the complete, deterministic first-turn prompt for one target node."""

    if round_number < 1:
        raise ValueError("round_number must be at least 1")
    if not target_node_id.strip():
        raise ValueError("target_node_id cannot be empty")

    schema_text = (
        schema_contract
        if isinstance(schema_contract, str)
        else _json_text(schema_contract)
    )
    prompt = PROMPT_TEMPLATE.format(
        schema_contract=schema_text,
        global_overview=_json_text(global_overview),
        round_number=round_number,
        target_node_id=target_node_id,
        local_context=_json_text(local_context),
        semantic_dimensions=semantic_dimensions_as_text(),
    )
    return prompt


def run_node_improvement(
    *,
    repository: NarrativeGraphRepository,
    thread: ModelSession,
    schema_contract: str | Mapping[str, Any],
    target_node_id: str,
    round_number: int,
    global_overview: Mapping[str, Any] | None = None,
    log_fields: dict[str, Any] | None = None,
    log_event: LogEvent | None = None,
) -> NodeImprovementResult:
    """Fetch context and request one independent proposal for one target node.

    An optional ``global_overview`` may be reused while the graph is unchanged.
    """

    graph_id = repository.graph_id
    overview = (
        dict(global_overview)
        if global_overview is not None
        else repository.get_global_overview(graph_id)
    )
    local_context = repository.get_local_context(graph_id, target_node_id)
    prompt = build_improvement_prompt(
        schema_contract=schema_contract,
        global_overview=overview,
        round_number=round_number,
        target_node_id=target_node_id,
        local_context=local_context,
    )

    with logged_operation(
        log_event, "proposal", "proposer_status", **(log_fields or {}),
    ) as fields:
        fields["prompt_word_count"] = len(prompt.split())
        fields["prompt_char_count"] = len(prompt)
        try:
            sdk_result = thread.run(prompt)
        finally:
            fields["ended_at_utc"] = utc_now()
        raw_response = sdk_result.final_response.strip()
        proposal = _parse_json_object(raw_response)
        if proposal.get("target_node_id") != target_node_id:
            raise InvalidModelResponseError("Proposal target_node_id does not match the requested target")
        if proposal.get("graph_id") != graph_id or proposal.get("round_number") != round_number:
            raise InvalidModelResponseError("Proposal graph_id or round_number does not match the request")
        if isinstance(proposal.get("operations"), list):
            fields["candidate_operation_count"] = len(proposal["operations"])
            fields["proposed_node_count"] = sum(
                isinstance(operation, Mapping) and operation.get("operation") == "create_node"
                for operation in proposal["operations"]
            )
            fields["proposed_relationship_count"] = sum(
                isinstance(operation, Mapping) and operation.get("operation") == "create_relationship"
                for operation in proposal["operations"]
            )

    return NodeImprovementResult(
        graph_id=graph_id,
        target_node_id=target_node_id,
        round_number=round_number,
        prompt=prompt,
        raw_response=raw_response,
        proposal=proposal,
        target_node_types=tuple(local_context.get("focus_node", {}).get("node_types", ())),
        sampled_neighbor_ids=tuple(node["id"] for node in local_context.get("connected_nodes", [])),
    )


def write_node_improvement_result(
    result: NodeImprovementResult,
    output_path: Path,
) -> Path:
    """Persist the complete observable result of one target node call as UTF-8 JSON."""

    output_path = Path(output_path)
    if output_path.resolve().is_relative_to((PROJECT_ROOT / "test_outputs").resolve()):
        raise ValueError("test_outputs is a read-only archive; choose another output directory")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "graph_id": result.graph_id,
        "target_node_id": result.target_node_id,
        "target_node_types": list(result.target_node_types),
        "sampled_neighbor_ids": list(result.sampled_neighbor_ids),
        "round_number": result.round_number,
        "prompt": result.prompt,
        "raw_response": result.raw_response,
        "proposal": result.proposal,
    }
    output_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return output_path


def _json_text(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        default=str,
    )


def _parse_json_object(raw_response: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_response)
    except json.JSONDecodeError as exc:
        raise InvalidModelResponseError(
            "model response is not valid JSON"
        ) from exc
    if not isinstance(parsed, dict):
        raise InvalidModelResponseError(
            "model response must be a JSON object"
        )
    return parsed
