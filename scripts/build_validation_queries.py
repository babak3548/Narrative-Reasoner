"""Build and live-test Cypher queries for the narrative validation rules.

The output intentionally contains no Neo4j credentials.  Each query returns
violations; an empty result therefore means that the represented graph passes
that rule.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import truststore
from neo4j import GraphDatabase


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = PROJECT_ROOT / "db_schema.json"
CONFIG_PATH = PROJECT_ROOT / "config.json"
OUTPUT_PATH = PROJECT_ROOT / "narrative_validation_rules.json"


def rule(
    rule_id: str,
    rule_type: str,
    title: str,
    description: str,
    cypher_query: str,
) -> dict[str, Any]:
    return {
        "id": rule_id,
        "type": rule_type,
        "title": title,
        "description": description,
        "cypher_query": cypher_query.strip(),
    }


RULES = [
    rule(
        "HR-01",
        "error",
        "Letter authorship and narration",
        "Returns each Letter that does not have exactly one Character writer and exactly one Narrator, has inconsistent writer or narrator IDs, or has a narrator character_id that does not match the writer.",
        """
MATCH (letter:Letter)
CALL (letter) {
  OPTIONAL MATCH (writer)-[:WROTE]->(letter)
  RETURN collect(DISTINCT writer) AS writers
}
CALL (letter) {
  OPTIONAL MATCH (letter)-[:NARRATED_BY]->(narrator:Narrator)
  RETURN collect(DISTINCT narrator) AS narrators
}
WITH letter, writers, narrators
WHERE size(writers) <> 1
   OR any(writer IN writers WHERE NOT writer:Character)
   OR size(narrators) <> 1
   OR any(narrator IN narrators WHERE narrator.character_id IS NULL)
   OR (size(writers) = 1 AND letter.writer_id <> writers[0].id)
   OR (size(narrators) = 1 AND letter.narrator_id <> narrators[0].id)
   OR (size(writers) = 1 AND size(narrators) = 1
       AND narrators[0].character_id <> writers[0].id)
RETURN letter.graph_id AS graph_id, 'HR-01' AS rule_id,
       letter.id AS entity_id, letter.label AS entity_label,
       [writer IN writers | writer.id] AS writer_ids,
       [narrator IN narrators | narrator.id] AS narrator_ids,
       'Letter must have one Character writer who is also its narrator' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "HR-02",
        "error",
        "Letter recipient",
        "Returns Letters that have no Character recipient, have inconsistent ADDRESSED_TO and SENT_TO recipients, or have a receiver_id that does not identify those recipients.",
        """
MATCH (letter:Letter)
CALL (letter) {
  OPTIONAL MATCH (letter)-[:ADDRESSED_TO]->(receiver)
  RETURN collect(DISTINCT receiver) AS addressed
}
CALL (letter) {
  OPTIONAL MATCH (letter)-[:SENT_TO]->(receiver)
  RETURN collect(DISTINCT receiver) AS sent
}
WITH letter, addressed, sent,
     [receiver IN addressed + sent WHERE receiver:Character | receiver.id] AS receiver_ids
WHERE size(receiver_ids) = 0
   OR any(receiver IN addressed + sent WHERE NOT receiver:Character)
   OR letter.receiver_id IS NULL
   OR NOT letter.receiver_id IN receiver_ids
   OR any(receiver IN addressed WHERE NOT receiver.id IN [item IN sent | item.id])
   OR any(receiver IN sent WHERE NOT receiver.id IN [item IN addressed | item.id])
RETURN letter.graph_id AS graph_id, 'HR-02' AS rule_id,
       letter.id AS entity_id, letter.label AS entity_label,
       receiver_ids,
       'Letter receiver is missing or inconsistent' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "HR-03",
        "error",
        "Letter writing time",
        "Returns Letters that do not have exactly one OCCURS_AT relationship to a TimePoint with a writing-time role, or whose timepoint_id is inconsistent with that relationship.",
        """
MATCH (letter:Letter)
CALL (letter) {
  OPTIONAL MATCH (letter)-[occurs:OCCURS_AT]->(timepoint:TimePoint)
  WHERE occurs.temporal_role IN ['writing time', 'writing_time', 'written_at']
  RETURN collect(DISTINCT timepoint) AS writing_times
}
WITH letter, writing_times
WHERE size(writing_times) <> 1
   OR letter.timepoint_id IS NULL
   OR (size(writing_times) = 1 AND letter.timepoint_id <> writing_times[0].id)
RETURN letter.graph_id AS graph_id, 'HR-03' AS rule_id,
       letter.id AS entity_id, letter.label AS entity_label,
       [timepoint IN writing_times | timepoint.id] AS writing_time_ids,
       'Letter must have one traceable writing time' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "HR-04",
        "error",
        "Writer knowledge boundary",
        "For explicit Secret content in MENTIONS, REVEALS, or HIDES, checks writer access through holders, knowledge relationships, knowledge_before, or a previously received Letter. Free-form analysis of Letter text is outside the schema's capabilities.",
        """
MATCH (writer)-[:WROTE]->(letter:Letter)-[content:MENTIONS|REVEALS|HIDES]->(subject:Secret)
OPTIONAL MATCH (before:KnowledgeState {graph_id: letter.graph_id, id: letter.knowledge_before})
WHERE before.character_id = writer.id
WITH DISTINCT writer, letter, subject, type(content) AS content_relation, before
WHERE NOT (
  writer.id IN coalesce(subject.holders, [])
  OR subject.id IN coalesce(before.knows, [])
  OR subject.id IN coalesce(before.believes, [])
  OR subject.id IN coalesce(before.misunderstands, [])
  OR EXISTS { MATCH (writer)-[:KNOWS|BELIEVES|MISUNDERSTANDS]->(subject) }
  OR EXISTS {
    MATCH (prior:Letter)-[:BEFORE*1..]->(letter)
    WHERE prior.graph_id = letter.graph_id
      AND EXISTS { MATCH (prior)-[:SENT_TO|ADDRESSED_TO]->(writer) }
      AND EXISTS { MATCH (prior)-[:MENTIONS|REVEALS]->(subject) }
  }
)
RETURN letter.graph_id AS graph_id, 'HR-04' AS rule_id,
       letter.id AS entity_id, letter.label AS entity_label,
       writer.id AS writer_id, subject.id AS inaccessible_subject_id,
       content_relation,
       'Writer has no represented knowledge/access path to this secret' AS detail
ORDER BY graph_id, entity_id, inaccessible_subject_id
        """,
    ),
    rule(
        "HR-05",
        "error",
        "Contradictory knowledge and ignorance",
        "Reports overlap between knows and does_not_know in one KnowledgeState, or KNOWS and DOES_NOT_KNOW relationships with the same temporal context.",
        """
MATCH (state:KnowledgeState)
UNWIND [subject_id IN coalesce(state.knows, [])
        WHERE subject_id IN coalesce(state.does_not_know, [])] AS subject_id
RETURN state.graph_id AS graph_id, 'HR-05' AS rule_id,
       state.id AS entity_id, state.label AS entity_label,
       subject_id, state.valid_at AS temporal_context,
       'Same KnowledgeState contains KNOWS and DOES_NOT_KNOW' AS detail
UNION ALL
MATCH (character:Character)-[knows:KNOWS]->(subject)<-[not_knows:DOES_NOT_KNOW]-(character)
WHERE coalesce(knows.valid_from, '') = coalesce(not_knows.valid_during, '')
RETURN character.graph_id AS graph_id, 'HR-05' AS rule_id,
       character.id AS entity_id, character.label AS entity_label,
       subject.id AS subject_id,
       coalesce(knows.valid_from, not_knows.valid_during) AS temporal_context,
       'Character has KNOWS and DOES_NOT_KNOW in the same temporal context' AS detail
ORDER BY graph_id, entity_id, subject_id
        """,
    ),
    rule(
        "HR-06",
        "error",
        "Source of knowledge acquisition",
        "Finds newly added knows, believes, or misunderstands topics along a BEFORE chain in the knowledge_progression layer and reports states without a CHANGES relationship that has a traceable narrative source and previous_state.",
        """
MATCH (previous:KnowledgeState)-[progress:BEFORE]->(current:KnowledgeState)
WHERE progress.layer = 'knowledge_progression'
WITH previous, current,
     [item IN coalesce(current.knows, [])
      WHERE NOT item IN coalesce(previous.knows, [])] +
     [item IN coalesce(current.believes, [])
      WHERE NOT item IN coalesce(previous.believes, [])] +
     [item IN coalesce(current.misunderstands, [])
      WHERE NOT item IN coalesce(previous.misunderstands, [])] AS acquired
WHERE size(acquired) > 0
  AND NOT EXISTS {
    MATCH (source)-[change:CHANGES]->(current)
    WHERE (source:Letter OR source:Event OR source:Action OR source:Fragment
           OR source:Character OR source:Claim)
      AND change.previous_state = previous.id
  }
RETURN current.graph_id AS graph_id, 'HR-06' AS rule_id,
       current.id AS entity_id, current.label AS entity_label,
       previous.id AS previous_state_id, acquired AS acquired_subject_ids,
       'Knowledge acquisition has no traceable CHANGES source' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "HR-07",
        "error",
        "Knowledge acquired after receiving and reading a Letter",
        "Treats CHANGES from a Letter to a KnowledgeState as evidence that the Letter was read, then checks the knowledge-state owner, the Letter recipient, and the temporal order from the Letter to valid_at.",
        """
MATCH (letter:Letter)-[:CHANGES]->(state:KnowledgeState)
CALL (letter) {
  OPTIONAL MATCH (letter)-[:SENT_TO|ADDRESSED_TO]->(receiver:Character)
  RETURN collect(DISTINCT receiver.id) AS receiver_ids
}
OPTIONAL MATCH (letter)-[:OCCURS_AT]->(letter_time:TimePoint)
OPTIONAL MATCH (state_time:TimePoint {graph_id: state.graph_id, id: state.valid_at})
WITH DISTINCT letter, state, receiver_ids, letter_time, state_time
WHERE NOT state.character_id IN receiver_ids
   OR letter_time IS NULL
   OR state_time IS NULL
   OR NOT (letter_time = state_time
           OR EXISTS { MATCH (letter_time)-[:BEFORE*1..]->(state_time) })
RETURN letter.graph_id AS graph_id, 'HR-07' AS rule_id,
       letter.id AS entity_id, letter.label AS entity_label,
       state.id AS knowledge_state_id, state.character_id AS knowledge_owner_id,
       receiver_ids,
       'Letter-based knowledge is assigned to a non-receiver or too early' AS detail
ORDER BY graph_id, entity_id, knowledge_state_id
        """,
    ),
    rule(
        "HR-08",
        "error",
        "Reply sequence and role reversal",
        "Checks every RESPONDS_TO relationship between two Letters: the reply must occur after the previous Letter, the reply writer must be the previous recipient, and the reply narrator must represent that same Character.",
        """
MATCH (reply:Letter)-[:RESPONDS_TO]->(previous:Letter)
CALL (previous) {
  OPTIONAL MATCH (previous)-[:SENT_TO|ADDRESSED_TO]->(receiver:Character)
  RETURN collect(DISTINCT receiver.id) AS previous_receiver_ids
}
CALL (reply) {
  OPTIONAL MATCH (writer)-[:WROTE]->(reply)
  RETURN collect(DISTINCT writer) AS reply_writers
}
CALL (reply) {
  OPTIONAL MATCH (reply)-[:NARRATED_BY]->(narrator:Narrator)
  RETURN collect(DISTINCT narrator) AS reply_narrators
}
OPTIONAL MATCH (previous)-[:OCCURS_AT]->(previous_time:TimePoint)
OPTIONAL MATCH (reply)-[:OCCURS_AT]->(reply_time:TimePoint)
WITH DISTINCT reply, previous, previous_receiver_ids, reply_writers,
     reply_narrators, previous_time, reply_time
WHERE size(reply_writers) <> 1
   OR NOT reply_writers[0].id IN previous_receiver_ids
   OR size(reply_narrators) <> 1
   OR reply_narrators[0].character_id <> reply_writers[0].id
   OR previous_time IS NULL OR reply_time IS NULL
   OR NOT EXISTS { MATCH (previous_time)-[:BEFORE*1..]->(reply_time) }
RETURN reply.graph_id AS graph_id, 'HR-08' AS rule_id,
       reply.id AS entity_id, reply.label AS entity_label,
       previous.id AS previous_letter_id, previous_receiver_ids,
       [writer IN reply_writers | writer.id] AS reply_writer_ids,
       'Reply order or writer/receiver/narrator role reversal is invalid' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "HR-09",
        "error",
        "Valid temporal position",
        "Reports major Events, all Actions, and Letters with is_narrative_action when they do not have exactly one TimePoint or their timepoint_id is inconsistent with it.",
        """
MATCH (entity)
WHERE (entity:Event AND entity.major_event = true)
   OR entity:Action
   OR (entity:Letter AND entity.is_narrative_action = true)
CALL (entity) {
  OPTIONAL MATCH (entity)-[:OCCURS_AT]->(timepoint:TimePoint)
  RETURN collect(DISTINCT timepoint) AS timepoints
}
WITH entity, timepoints
WHERE size(timepoints) <> 1
   OR (entity.timepoint_id IS NOT NULL
       AND size(timepoints) = 1
       AND entity.timepoint_id <> timepoints[0].id)
RETURN entity.graph_id AS graph_id, 'HR-09' AS rule_id,
       entity.id AS entity_id, entity.label AS entity_label,
       labels(entity) AS entity_types,
       [timepoint IN timepoints | timepoint.id] AS timepoint_ids,
       'Major or temporally significant entity lacks one valid temporal position' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "HR-10",
        "error",
        "Temporal consistency",
        "Finds pairs of TimePoints where both a BEFORE path and an AFTER path lead from the first point to the second; Events obtain their positions through OCCURS_AT relationships to these points.",
        """
MATCH (first:TimePoint), (second:TimePoint)
WHERE first.graph_id = second.graph_id AND first.id <> second.id
  AND EXISTS { MATCH (first)-[:BEFORE*1..]->(second) }
  AND EXISTS { MATCH (first)-[:AFTER*1..]->(second) }
OPTIONAL MATCH (first_event:Event)-[:OCCURS_AT]->(first)
OPTIONAL MATCH (second_event:Event)-[:OCCURS_AT]->(second)
RETURN first.graph_id AS graph_id, 'HR-10' AS rule_id,
       first.id AS entity_id, first.label AS entity_label,
       second.id AS conflicting_with_id,
       collect(DISTINCT first_event.id) AS first_event_ids,
       collect(DISTINCT second_event.id) AS second_event_ids,
       'Temporal position is both BEFORE and AFTER the same position' AS detail
ORDER BY graph_id, entity_id, conflicting_with_id
        """,
    ),
    rule(
        "HR-11",
        "error",
        "Absence of temporal cycles",
        "Finds directed cycles separately in BEFORE and AFTER. Separation is required because recording both A-BEFORE-B and B-AFTER-A is a consistent representation of one ordering in this model.",
        """
MATCH path = (entity)-[:BEFORE*1..]->(entity)
RETURN DISTINCT entity.graph_id AS graph_id, 'HR-11' AS rule_id,
       entity.id AS entity_id, entity.label AS entity_label,
       'BEFORE' AS relationship_type,
       [node IN nodes(path) | node.id] AS cycle_node_ids,
       'Temporal cycle found' AS detail
UNION ALL
MATCH path = (entity)-[:AFTER*1..]->(entity)
RETURN DISTINCT entity.graph_id AS graph_id, 'HR-11' AS rule_id,
       entity.id AS entity_id, entity.label AS entity_label,
       'AFTER' AS relationship_type,
       [node IN nodes(path) | node.id] AS cycle_node_ids,
       'Temporal cycle found' AS detail
ORDER BY graph_id, relationship_type, entity_id
        """,
    ),
    rule(
        "HR-12",
        "error",
        "Cause precedes effect",
        "Checks each CAUSES relationship against OCCURS_AT at both endpoints and reports a relationship when either time is unknown or the cause TimePoint has no BEFORE path to the effect TimePoint.",
        """
MATCH (cause)-[:CAUSES]->(effect)
OPTIONAL MATCH (cause)-[:OCCURS_AT]->(cause_time:TimePoint)
OPTIONAL MATCH (effect)-[:OCCURS_AT]->(effect_time:TimePoint)
WITH DISTINCT cause, effect, cause_time, effect_time
WHERE cause_time IS NULL OR effect_time IS NULL
   OR NOT EXISTS { MATCH (cause_time)-[:BEFORE*1..]->(effect_time) }
RETURN cause.graph_id AS graph_id, 'HR-12' AS rule_id,
       cause.id AS entity_id, cause.label AS entity_label,
       effect.id AS effect_id,
       cause_time.id AS cause_time_id, effect_time.id AS effect_time_id,
       'Cause lacks a strict, traceable temporal precedence over effect' AS detail
ORDER BY graph_id, entity_id, effect_id
        """,
    ),
    rule(
        "HR-13",
        "error",
        "Traceable cause for major developments",
        "Reports major Events, Denouements, and explicit changes between a Character's initial and final states when they have no incoming CAUSES relationship.",
        """
MATCH (development)
WHERE ((development:Event AND development.major_event = true)
    OR development:Denouement
    OR (development:Character
        AND development.initial_shadow_status IS NOT NULL
        AND development.final_shadow_status IS NOT NULL
        AND development.initial_shadow_status <> development.final_shadow_status))
  AND NOT EXISTS { MATCH ()-[:CAUSES]->(development) }
RETURN development.graph_id AS graph_id, 'HR-13' AS rule_id,
       development.id AS entity_id, development.label AS entity_label,
       labels(development) AS entity_types,
       'Major development has no incoming traceable cause' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "HR-14",
        "error",
        "Secret access and revelation",
        "Checks REVEALS relationships: a Secret must have an initial status and reveal path, the source must appear in reveal_path, and when the source is a Letter its writer must have access through holders, KNOWS, or knowledge_before.",
        """
MATCH (source)-[:REVEALS]->(secret:Secret)
OPTIONAL MATCH (writer)-[:WROTE]->(source)
OPTIONAL MATCH (before:KnowledgeState {graph_id: source.graph_id, id: source.knowledge_before})
WHERE before.character_id = writer.id
WITH DISTINCT source, secret, writer, before
WHERE secret.initial_status IS NULL OR trim(toString(secret.initial_status)) = ''
   OR source.id IS NULL OR NOT source.id IN coalesce(secret.reveal_path, [])
   OR (source:Letter AND (
       writer IS NULL OR NOT writer:Character OR NOT (
         writer.id IN coalesce(secret.holders, [])
         OR secret.id IN coalesce(before.knows, [])
         OR EXISTS { MATCH (writer)-[:KNOWS]->(secret) }
       )
   ))
RETURN source.graph_id AS graph_id, 'HR-14' AS rule_id,
       source.id AS entity_id, source.label AS entity_label,
       secret.id AS secret_id, writer.id AS writer_id,
       'Secret existence/reveal path or revealer access is invalid' AS detail
ORDER BY graph_id, entity_id, secret_id
        """,
    ),
    rule(
        "HR-15",
        "error",
        "Logical contradiction",
        "Reports two Claims with the same subject_id and explicit true and false statuses unless truth_status indicates uncertainty, false belief, misleading information, misunderstanding, deception, conflicting testimony, or error.",
        """
MATCH (first:Claim)-[:CONTRADICTS]-(second:Claim)
WHERE first.graph_id = second.graph_id AND first.id < second.id
  AND first.subject_id = second.subject_id
  AND ((toLower(first.truth_status) STARTS WITH 'true'
        AND toLower(second.truth_status) STARTS WITH 'false')
       OR (toLower(first.truth_status) STARTS WITH 'false'
           AND toLower(second.truth_status) STARTS WITH 'true'))
  AND none(marker IN ['uncertain', 'belief', 'misleading', 'misunderstanding',
                      'deception', 'testimony', 'error', 'partial']
           WHERE toLower(first.truth_status) CONTAINS marker
              OR toLower(second.truth_status) CONTAINS marker)
RETURN first.graph_id AS graph_id, 'HR-15' AS rule_id,
       first.id AS entity_id, first.label AS entity_label,
       second.id AS conflicting_claim_id, first.subject_id AS subject_id,
       first.truth_status AS first_truth_status,
       second.truth_status AS second_truth_status,
       'Same proposition is explicitly true and false without an exception marker' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "WR-01",
        "warning",
        "Letter narrative function",
        "Warns about a Letter that has neither a meaningful narrative_function nor a relationship representing narrative change or effect.",
        """
MATCH (letter:Letter)
WHERE (letter.narrative_function IS NULL
       OR trim(toString(letter.narrative_function)) = '')
  AND NOT EXISTS {
    MATCH (letter)-[:CHANGES|CAUSES|REVEALS|HIDES|CONTRADICTS|INTENSIFIES|PROVOKES]->()
  }
RETURN letter.graph_id AS graph_id, 'WR-01' AS rule_id,
       letter.id AS entity_id, letter.label AS entity_label,
       'Letter has no represented narrative function' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "WR-02",
        "warning",
        "Intended effect on the recipient",
        "Warns about a Letter with an empty intended_effect or no Character recipient on whom that effect can operate.",
        """
MATCH (letter:Letter)
WHERE letter.intended_effect IS NULL
   OR trim(toString(letter.intended_effect)) = ''
   OR NOT EXISTS { MATCH (letter)-[:SENT_TO|ADDRESSED_TO]->(:Character) }
RETURN letter.graph_id AS graph_id, 'WR-02' AS rule_id,
       letter.id AS entity_id, letter.label AS entity_label,
       letter.intended_effect AS intended_effect,
       'Letter lacks a clear intended effect or receiver' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "WR-03",
        "warning",
        "Subsequent narrative consequence of a Letter",
        "Warns about important Letters with is_narrative_action=true when they have no CAUSES, REVEALS, HIDES, CONTRADICTS, INTENSIFIES, CHANGES, or PROVOKES relationship to a consequence.",
        """
MATCH (letter:Letter)
WHERE letter.is_narrative_action = true
  AND NOT EXISTS {
    MATCH (letter)-[:CAUSES|REVEALS|HIDES|CONTRADICTS|INTENSIFIES|CHANGES|PROVOKES]->()
  }
RETURN letter.graph_id AS graph_id, 'WR-03' AS rule_id,
       letter.id AS entity_id, letter.label AS entity_label,
       'Important letter has no represented later narrative consequence' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "WR-04",
        "warning",
        "Narrative effect of a Secret",
        "Warns about Secrets with narrative_effect when they have no observable effect, and reports a revelation that does not lead directly or through a CAUSES path to a KnowledgeState containing the same Secret.",
        """
MATCH (secret:Secret)
WHERE secret.narrative_effect IS NOT NULL
  AND trim(toString(secret.narrative_effect)) <> ''
  AND NOT EXISTS { MATCH ()-[:REVEALS|HIDES]->(secret) }
  AND NOT EXISTS { MATCH (secret)-[:CAUSES|CHANGES|INTENSIFIES|SUPPORTED_BY]->() }
RETURN secret.graph_id AS graph_id, 'WR-04' AS rule_id,
       secret.id AS entity_id, secret.label AS entity_label,
       'Major secret has no observable narrative effect' AS detail
UNION ALL
MATCH (source)-[:REVEALS]->(secret:Secret)
WHERE NOT EXISTS {
  MATCH (source)-[:CHANGES]->(state:KnowledgeState)
  WHERE secret.id IN coalesce(state.knows, [])
     OR secret.id IN coalesce(state.believes, [])
     OR secret.id IN coalesce(state.misunderstands, [])
}
AND NOT EXISTS {
  MATCH (source)-[:CAUSES*1..3]->(event)-[:CHANGES]->(state:KnowledgeState)
  WHERE secret.id IN coalesce(state.knows, [])
     OR secret.id IN coalesce(state.believes, [])
     OR secret.id IN coalesce(state.misunderstands, [])
}
RETURN source.graph_id AS graph_id, 'WR-04' AS rule_id,
       source.id AS entity_id, source.label AS entity_label,
       'Revelation of ' + secret.id + ' has no represented knowledge-state update' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "WR-05",
        "warning",
        "Motif and theme support",
        "Warns about a significant Motif when it lacks a SYMBOLIZES or INTENSIFIES link to a Theme or lacks a MENTIONS context; a recurrent Motif must appear in more than one context.",
        """
MATCH (motif:Motif)
CALL (motif) {
  OPTIONAL MATCH (context)-[:MENTIONS]->(motif)
  WHERE context:Letter OR context:Fragment OR context:Event
  RETURN collect(DISTINCT context) AS contexts
}
WITH motif, contexts
WHERE NOT EXISTS { MATCH (motif)-[:SYMBOLIZES|INTENSIFIES]->(:Theme) }
   OR size(contexts) = 0
   OR (motif.recurrent = true AND size(contexts) < 2)
RETURN motif.graph_id AS graph_id, 'WR-05' AS rule_id,
       motif.id AS entity_id, motif.label AS entity_label,
       size(contexts) AS context_count,
       'Motif lacks theme support, narrative context, or repeated appearances' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "WR-06",
        "warning",
        "Theme support",
        "Because the schema has no main indicator, treats every Theme as primary and warns about a Theme supported by fewer than two distinct narrative elements through SYMBOLIZES or INTENSIFIES.",
        """
MATCH (theme:Theme)
CALL (theme) {
  OPTIONAL MATCH (element)-[:SYMBOLIZES|INTENSIFIES]->(theme)
  WHERE element:Motif OR element:Event OR element:Letter OR element:Character
     OR element:Emotion OR element:Fragment OR element:Denouement
  RETURN collect(DISTINCT element) AS supporting_elements
}
WITH theme, supporting_elements
WHERE size(supporting_elements) < 2
RETURN theme.graph_id AS graph_id, 'WR-06' AS rule_id,
       theme.id AS entity_id, theme.label AS entity_label,
       [element IN supporting_elements | element.id] AS supporting_element_ids,
       'Theme is supported by fewer than two narrative elements' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "WR-07",
        "warning",
        "Character development",
        "Treats a Character with an explicit state change or a main or focal role as major and warns when fewer than two distinct items from Letters, Actions, knowledge, goals, causes, or emotions provide evidence of development.",
        """
MATCH (character:Character)
WHERE (character.initial_shadow_status IS NOT NULL
       AND character.final_shadow_status IS NOT NULL
       AND character.initial_shadow_status <> character.final_shadow_status)
   OR toLower(character.role) CONTAINS 'main'
   OR toLower(character.role) CONTAINS 'major'
   OR toLower(character.role) CONTAINS 'protagonist'
   OR character.role CONTAINS 'main'
   OR character.role CONTAINS 'focal'
CALL (character) {
  OPTIONAL MATCH (character)-[relation]-(evidence)
  WHERE type(relation) IN ['WROTE', 'SENT_TO', 'ADDRESSED_TO', 'KNOWS',
                           'DOES_NOT_KNOW', 'CHANGES', 'CAUSES',
                           'HAS_EMOTION', 'HAS_GOAL']
    AND (evidence:Letter OR evidence:Event OR evidence:Action
         OR evidence:KnowledgeState OR evidence:Emotion OR evidence:NarrativeGoal)
  RETURN collect(DISTINCT evidence) AS evidence_items
}
WITH character, evidence_items
WHERE size(evidence_items) < 2
RETURN character.graph_id AS graph_id, 'WR-07' AS rule_id,
       character.id AS entity_id, character.label AS entity_label,
       [item IN evidence_items | item.id] AS evidence_ids,
       'Major character development has fewer than two traceable evidence items' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "WR-08",
        "warning",
        "Relationship transformation",
        "Treats CHANGES relationships whose dimension concerns relationship, trust, or suspicion as major relationship changes; a Letter source requires distinct writer and recipient Characters and a known time, while other sources require a traceable cause or time.",
        """
MATCH (source)-[change:CHANGES]->(state)
WHERE toLower(toString(change.dimension)) CONTAINS 'relationship'
   OR toString(change.dimension) CONTAINS 'relationship'
   OR toString(change.dimension) CONTAINS 'trust'
   OR toString(change.dimension) CONTAINS 'suspicion'
OPTIONAL MATCH (writer:Character)-[:WROTE]->(source)
OPTIONAL MATCH (source)-[:SENT_TO|ADDRESSED_TO]->(receiver:Character)
OPTIONAL MATCH (source)-[:OCCURS_AT]->(timepoint:TimePoint)
WITH DISTINCT source, change, state, writer, receiver, timepoint
WHERE (source:Letter AND (
         writer IS NULL OR receiver IS NULL OR writer = receiver OR timepoint IS NULL
       ))
   OR (NOT source:Letter AND timepoint IS NULL
       AND NOT EXISTS { MATCH ()-[:CAUSES]->(source) })
RETURN source.graph_id AS graph_id, 'WR-08' AS rule_id,
       source.id AS entity_id, source.label AS entity_label,
       change.dimension AS relationship_dimension,
       writer.id AS first_character_id, receiver.id AS second_character_id,
       'Relationship transformation lacks two characters or an intervening trace' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "WR-09",
        "warning",
        "Narrative fragment connectivity",
        "Warns about a Fragment that has no temporal, thematic, emotional, causal, character-based, or event-based relationship.",
        """
MATCH (fragment:Fragment)
WHERE NOT EXISTS {
  MATCH (fragment)-[relation]-()
  WHERE type(relation) IN ['BEFORE', 'AFTER', 'OCCURS_AT', 'MENTIONS',
                           'SYMBOLIZES', 'INTENSIFIES', 'HAS_EMOTION',
                           'CAUSES', 'CHANGES', 'SUPPORTED_BY', 'REVEALS',
                           'HIDES', 'CONTRADICTS']
}
RETURN fragment.graph_id AS graph_id, 'WR-09' AS rule_id,
       fragment.id AS entity_id, fragment.label AS entity_label,
       'Fragment is isolated from all supported narrative dimensions' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
    rule(
        "WR-10",
        "warning",
        "Global narrative connectivity",
        "For each graph_id, uses the smallest ID among important entity types as an anchor and warns about any Character, Letter, Event, Secret, Theme, Motif, or Fragment with no undirected path to that anchor.",
        """
MATCH (candidate)
WHERE any(label IN labels(candidate)
          WHERE label IN ['Character', 'Letter', 'Event', 'Secret',
                          'Theme', 'Motif', 'Fragment'])
WITH candidate.graph_id AS graph_id, min(candidate.id) AS anchor_id
MATCH (anchor {graph_id: graph_id, id: anchor_id})
MATCH (entity {graph_id: graph_id})
WHERE any(label IN labels(entity)
          WHERE label IN ['Character', 'Letter', 'Event', 'Secret',
                          'Theme', 'Motif', 'Fragment'])
  AND entity <> anchor
  AND NOT EXISTS {
    MATCH path = shortestPath((anchor)-[*1..100]-(entity))
  }
RETURN entity.graph_id AS graph_id, 'WR-10' AS rule_id,
       entity.id AS entity_id, entity.label AS entity_label,
       anchor.id AS component_anchor_id,
       'Important narrative entity is outside the anchor connected component' AS detail
ORDER BY graph_id, entity_id
        """,
    ),
]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_schema_references(rules: list[dict[str, Any]], schema_doc: dict[str, Any]) -> None:
    schema = schema_doc["schema"]
    labels = {item["label"] for item in schema["labels"]}
    relationships = {
        item["relationshipType"] for item in schema["relationship_types"]
    }

    # Tokens after ':' are labels or the first relationship type in a pattern.
    token_pattern = re.compile(r":([A-Za-z][A-Za-z0-9_]*)")
    known = labels | relationships
    unknown: dict[str, list[str]] = {}
    for item in rules:
        missing = sorted(set(token_pattern.findall(item["cypher_query"])) - known)
        if missing:
            unknown[item["id"]] = missing
    if unknown:
        raise ValueError(f"Queries reference tokens absent from db_schema.json: {unknown}")


def main() -> None:
    schema_doc = load_json(SCHEMA_PATH)
    config = load_json(CONFIG_PATH)
    validate_schema_references(RULES, schema_doc)

    truststore.inject_into_ssl()
    driver = GraphDatabase.driver(
        config["uri"],
        auth=(config["username"], config["password"]),
    )

    tested_at = datetime.now(timezone.utc).isoformat()
    tested_rules: list[dict[str, Any]] = []
    try:
        driver.verify_connectivity()
        server_agent = driver.get_server_info().agent
        for item in RULES:
            records, summary, _ = driver.execute_query(
                item["cypher_query"],
                database_=config["database"],
                routing_="r",
            )
            tested = dict(item)
            tested["test"] = {
                "status": "passed",
                "tested_at_utc": tested_at,
                "database": config["database"],
                "neo4j_server": server_agent,
                "violation_count": len(records),
            }
            tested_rules.append(tested)
            print(f"{item['id']}: passed ({len(records)} violation rows)")
    finally:
        driver.close()

    output = {
        "metadata": {
            "purpose": "Final Narrative Graph Validation Rules",
            "query_semantics": "Each Cypher query returns violations; zero rows means pass.",
            "schema_source": SCHEMA_PATH.name,
            "schema_exported_at_utc": schema_doc.get("exported_at_utc"),
            "connection_source": CONFIG_PATH.name,
            "credentials_included": False,
            "tested_at_utc": tested_at,
            "database": config["database"],
            "rule_count": len(tested_rules),
            "all_queries_executed": len(tested_rules) == len(RULES),
        },
        "rules": tested_rules,
    }
    OUTPUT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
