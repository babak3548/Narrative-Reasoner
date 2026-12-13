"""Generate English letters from the configured narrative graph: python letter_generator.py."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import truststore
from neo4j import GraphDatabase, READ_ACCESS
from openai import APIConnectionError, APIError, APIStatusError, OpenAI

from narrative_graph_improver import DEFAULT_CONFIG_PATH, Neo4jConfig
from openai_client import ModelAPIError, OpenAIConfig
from narrative_planning_contract import letter_narrative_constraints


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
MAX_ATTEMPTS = 3
LETTER_SEPARATOR = "\n-------------------------------------------------------------------------\n"

INVENTORY_QUERY = """
MATCH (l:Letter {graph_id: $graph_id})
RETURN l.id AS id, l.number AS number ORDER BY number, id
"""

GLOBAL_QUERY = """
MATCH (n {graph_id: $graph_id})
WHERE n:Letter OR n:NarrativeGoal OR 'Theme' IN labels(n)
WITH n ORDER BY n.number, n.id
WITH collect(n) AS nodes
RETURN [n IN nodes WHERE NOT n:Letter |
        {labels: labels(n), properties: properties(n)}] AS objectives_and_themes,
       [n IN nodes WHERE n:Letter |
        n{.id, .number, .writer_id, .receiver_id, .act, .dramatic_phase,
          .goal_id, .narrative_function, .key_claim, .narrative_action}] AS ordered_story_plan
"""

CONTEXT_QUERY = """
MATCH (letter:Letter {graph_id: $graph_id, id: $letter_id, number: $number})
OPTIONAL MATCH (letter)--(neighbor {graph_id: $graph_id})
WHERE neighbor <> letter
WITH letter, [letter] + collect(DISTINCT neighbor) AS selected
CALL (selected) {
    UNWIND selected AS n
    WITH n ORDER BY n.id
    RETURN collect({id: n.id, labels: labels(n), properties: properties(n)}) AS nodes
}
CALL (selected) {
    UNWIND selected AS a
    MATCH (a)-[r]->(b) WHERE b IN selected
    WITH r ORDER BY startNode(r).id, type(r), endNode(r).id, r.id
    RETURN collect({source_id: startNode(r).id, target_id: endNode(r).id,
                    type: type(r), properties: properties(r)}) AS relationships
}
CALL (selected) {
    UNWIND selected AS a
    MATCH (a)-[r]-(b {graph_id: $graph_id})
    WHERE NOT b IN selected AND any(label IN labels(b) WHERE label IN
        ['KnowledgeState', 'Secret', 'Motif', 'Theme', 'NarrativeGoal', 'Narrator', 'TimePoint', 'Place'])
    WITH b, r ORDER BY b.id, type(r), r.id
    RETURN collect(DISTINCT {id: b.id, labels: labels(b), properties: properties(b)}) AS support_nodes,
           collect({source_id: startNode(r).id, target_id: endNode(r).id,
                    type: type(r), properties: properties(r)}) AS support_relationships
}
RETURN {target_id: letter.id, nodes: nodes, relationships: relationships} AS local,
       {nodes: support_nodes, relationships: support_relationships} AS support
"""


def read_story(tx, graph_id):
    letters = tx.run(INVENTORY_QUERY, graph_id=graph_id).data()
    if not letters:
        raise ValueError(f"No letters found in graph {graph_id}")
    numbers = [letter["number"] for letter in letters]
    ids = [letter["id"] for letter in letters]
    if any(type(n) is not int or n < 1 for n in numbers) or len(set(numbers)) != len(numbers):
        raise ValueError("Letters must have distinct positive integer numbers")
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Letters must have distinct nonempty IDs")
    overview = tx.run(GLOBAL_QUERY, graph_id=graph_id).single(strict=True).data()
    return letters, overview


def read_context(tx, graph_id, letter):
    return tx.run(CONTEXT_QUERY, graph_id=graph_id, letter_id=letter["id"],
                  number=letter["number"]).single(strict=True).data()


def build_prompt(graph_id, letters, overview, local, support):
    target_id = local["target_id"]
    by_id = {n["id"]: n["properties"] for n in local["nodes"]}
    target = by_id[target_id]
    replies = []
    for edge in local["relationships"]:
        if edge["source_id"] == target_id and edge["type"] == "RESPONDS_TO":
            earlier = by_id[edge["target_id"]]
            if earlier.get("number", target["number"]) < target["number"]:
                replies.append({k: earlier[k] for k in ("id", "number", "key_claim") if k in earlier})

    def select(*keys):
        return {k: target[k] for k in keys if k in target}

    knowledge = select("knowledge_before", "key_claim", "goal_id", "tone")
    knowledge["responds_to"] = replies
    change = select("narrative_action", "knowledge_after", "intended_effect", "narrative_function")
    sections = [
        ("ROLE_AND_TASK", "Write the target letter of an epistolary novel using the graph below."),
        ("GENERATION_SETTINGS", {"graph_id": graph_id, "letter_count": len(letters),
                                 "language": "English", "target_length": "1 to 3 pages per letter"}),
        ("TARGET_LETTER", select("id", "number", "writer_id", "receiver_id", "narrator_id",
                                 "timepoint_id", "place_id", "act", "dramatic_phase", "emotion_id")),
        ("WRITER_KNOWLEDGE_AND_INTENT", knowledge),
        ("INTENDED_CHANGE", change),
        ("NARRATIVE_CONSTRAINTS", letter_narrative_constraints("graph")),
        ("LETTER_INVENTORY", letters),
        ("GLOBAL_GRAPH_CONTEXT", overview),
        ("LOCAL_GRAPH_CONTEXT", local),
        ("CONNECTED_SUPPORT_CONTEXT", support),
        ("OUTPUT_CONTRACT", "Return only the finished English letter, with an appropriate salutation "
         "and signature. Omit commentary, JSON, and other letters."),
    ]
    return "\n\n".join(f"{name}\n{value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}"
                       for name, value in sections)


def request_letter(client, config, prompt):
    response = client.responses.create(
        model=config.model, reasoning={"effort": config.reasoning_effort},
        input=prompt, text={"format": {"type": "text"}}, store=False,
    )
    if response.status != "completed":
        raise ModelAPIError(f"Response status: {response.status}")
    prose = (response.output_text or "").strip()
    if not prose:
        raise ModelAPIError("Response contained no letter text")
    return prose


def save_letter(path, prose):
    # Publish a complete UTF-8 file without replacing another run's output.
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(prose + "\n", encoding="utf-8")
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_saved_letters(path, count):
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    letters = text.split(LETTER_SEPARATOR)
    if not text or any(not letter.strip() for letter in letters) or len(letters) > count:
        raise ValueError(f"Existing letter output is invalid: {path.name}")
    return letters


def save_letters(path, letters):
    # Atomically publish the completed prefix so interrupted runs can resume.
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(LETTER_SEPARATOR.join(letters) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def generate_letters(session, graph_id, generate, output_dir=OUTPUT_DIR):
    letters, overview = session.execute_read(read_story, graph_id)
    output_dir = Path(output_dir)
    if output_dir.resolve().is_relative_to((Path(__file__).resolve().parent / "test_outputs").resolve()):
        raise ValueError("test_outputs is a read-only archive; choose another output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "garph_letters.txt"
    completed = read_saved_letters(path, len(letters))
    failures = 0
    for letter in letters[len(completed):]:
        errors = []
        try:
            context = session.execute_read(read_context, graph_id, letter)
            prompt = build_prompt(graph_id, letters, overview, **context)
            for attempt in range(1, MAX_ATTEMPTS + 1):
                try:
                    prose = generate(prompt)
                    break
                except (APIError, ModelAPIError) as exc:
                    # API error bodies may contain request or account details.
                    detail = type(exc).__name__
                    if isinstance(exc, APIStatusError):
                        detail += f" (HTTP {exc.status_code}, request ID {exc.request_id})"
                    elif isinstance(exc, ModelAPIError):
                        detail = str(exc)
                    elif isinstance(exc, APIConnectionError) and exc.__cause__:
                        detail += f" ({type(exc.__cause__).__name__})"
                    errors.append(f"Attempt {attempt}: {detail}")
            else:
                raise ModelAPIError("All generation attempts failed")
            save_letters(path, [*completed, prose.strip()])
            completed.append(prose.strip())
            print(f"Saved letter {letter['number']} in {path.name}")
        except Exception as exc:
            failures += 1
            errors.append(f"{type(exc).__name__}: {exc}")
            with (output_dir / f"{graph_id}_errors.txt").open("a", encoding="utf-8") as log:
                log.write(f"Graph {graph_id}, letter {letter['number']} ({letter['id']})\n")
                log.write("\n".join(errors) + "\n\n")
            print(f"Failed {path.name}. See {graph_id}_errors.txt")
            break
    return failures


def main():
    database = Neo4jConfig.from_json(DEFAULT_CONFIG_PATH)
    model = OpenAIConfig.from_json(DEFAULT_CONFIG_PATH)
    truststore.inject_into_ssl()
    with GraphDatabase.driver(database.uri, auth=(database.username, database.password)) as driver:
        with driver.session(database=database.database, default_access_mode=READ_ACCESS) as session:
            # The outer letter loop owns the entire three-request budget.
            with OpenAI(api_key=model.api_key, base_url=model.base_url,
                        timeout=model.timeout_seconds, max_retries=0) as client:
                return int(bool(generate_letters(session, database.graph_id,
                                lambda prompt: request_letter(client, model, prompt))))


if __name__ == "__main__":
    raise SystemExit(main())
