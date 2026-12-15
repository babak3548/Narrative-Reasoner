# Narrative Reasoner

Narrative Reasoner is a research prototype for investigating how graph-based planning can support literary story generation. It explores which narrative ideas, relationships, and quality dimensions can be improved by revising a story's graph skeleton before generating prose. The current implementation produces an English epistolary novel: a story told through letters.

The repository provides two workflows from the same topic and overview:

- **Text-plan workflow:** create a structured textual plan, then generate letters directly from that plan.
- **Graph workflow:** create a narrative graph in Neo4j, improve it through local proposals and verification, then generate letters from the resulting graph.

The text-plan workflow provides a comparison path. The graph workflow is the central proposed method. Its acceptance scores describe model judgments about represented story structure; they do not establish an empirical improvement in the final prose.

## How the graph workflow works

### 1. Build the initial skeleton

An LLM receives the topic, the overview, the requested number of letters, the graph schema, and the validation rules. It proposes a graph containing narrative entities and their relationships. Entities include letters, characters, events, goals, emotions, knowledge states, secrets, themes, and motifs.

The generated payload must satisfy the schema and Cypher validation rules before the initial graph is committed. The skeleton is a structured story plan; the actual letters are written later.

### 2. Select overlapping local subgraphs

Let the current narrative graph be $G_t=(V_t,E_t)$, with node labels and properties describing the story. For a target node $v$, define its one-hop neighborhood and a bounded random sample:

$$
N_1(v)=\{u\in V_t\setminus\{v\}:(v,u)\in E_t\text{ or }(u,v)\in E_t\},
\qquad B_k(v)\subseteq N_1(v),\quad |B_k(v)|=\min(k,|N_1(v)|).
$$

The local subgraph supplied to the proposer is:

$$
S_t(v)=\left(\{v\}\cup B_k(v),\ \{e\in E_t:e\text{ connects }v\text{ to a node in }B_k(v)\}\right).
$$

Here, $k$ is `max_neighbor_nodes`. Edge directions and properties are retained. The implementation provides the target's schema-declared properties and compact summaries of sampled neighbors, together with a global narrative overview.

These are overlapping, target-centered subgraphs, rather than a disjoint partition of the graph. The local subgraph focuses the proposal; it is not a separately stored story or a strict boundary on every permitted edit.

### 3. Propose and verify a change

For each active target, an LLM proposes schema-constrained operations: creating or deleting nodes and relationships, or changing their properties. The system copies the **whole source graph** into the temporary namespace `<graph_id>_temp` and applies the proposal there.

The current execution order is:

1. Check the proposed operations against the graph contract.
2. Apply them to the temporary graph.
3. Run the Cypher validation rules against the candidate graph.
4. Ask a separate LLM judge call to compare the actual before/after graph data.
5. Promote the candidate only when both structural and literary checks pass.

Verification therefore happens **before promotion to the main graph**. Invalid candidates are rejected without replacing the source graph. Promotion checks the source snapshot before starting its write transaction, then replaces the source atomically with the accepted candidate. The snapshot check does not lock out concurrent writers. Run only one graph-writing workflow per `graph_id` at a time; concurrent runs also share the same temporary namespace.

### 4. Judge literary improvement

The judge scores five fixed dimensions from 1 to 5, using graph evidence:

| Dimension | What it examines |
| --- | --- |
| Motivational depth | Whether actions and decisions have specific, plausible motives. |
| Conflict and stakes | Whether opposing intentions create meaningful pressure, choices, or risk. |
| Emotional credibility | Whether emotions and emotional changes fit the situation and affect behavior. |
| Relational subtext | Whether relationships convey supported tension, ambiguity, power, or concealed intentions. |
| Thematic resonance | Whether choices, consequences, and recurring elements develop the story's themes. |

These dimensions also consider style and voice plans explicitly represented in the graph. The judge does not evaluate final wording that has not yet been generated. The proposer and judge use separate calls with the same configured model and reasoning effort.

Let $\widetilde G_t$ be the candidate graph and $\Delta_j=s_j(\widetilde G_t)-s_j(G_t)$ the judge's score change for dimension $j$. The acceptance rule is:

$$
A_t=\mathrm{Valid}(\widetilde G_t)\ \land\ (\forall j,\Delta_j\geq0)\ \land\ (\exists j,\Delta_j>0),
\qquad
G_{t+1}=\begin{cases}\widetilde G_t,&A_t=\mathrm{true},\\G_t,&\text{otherwise}.\end{cases}
$$

At least one dimension must improve, and none may regress. An unchanged judgment is rejected; an API or judgment-format failure is recorded as an evaluation error.

### 5. Repeat from different narrative perspectives

The default loop targets `Letter`, `Character`, `NarrativeGoal`, and `Emotion` nodes. Targeting letters focuses attention on individual narrative units; targeting characters focuses attention on their motives and relationships. The Python loop API also accepts other types already declared in the schema, such as `Event`, through `target_node_types`. The supplied command below uses the default types.

This makes the node type a way to examine the same story from different perspectives. Introducing an entirely new type requires corresponding schema and validation support.

Each active target receives at most one attempt per round. After `inactivity_patience` consecutive attempts without an accepted change, it becomes inactive. Changes to its local context or the global overview can reactivate it. New targets can enter subsequent rounds. The loop stops when all targets are inactive, no targets remain, or `max_rounds` is reached; this stopping condition does not prove a global optimum.

### 6. Generate prose

The final writer reads the graph's ordered letters, local connections, relevant supporting entities, and global story context. It writes each letter as ordinary English prose.

## Structural verification

`db_schema.json` defines the graph contract. `narrative_validation_rules.json` currently contains 25 Cypher rules covering authorship and recipients, knowledge boundaries, reply order, temporal consistency, causality, secrets, contradictions, narrative consequences, thematic support, character and relationship development, and connectivity.

Each query returns violations: **zero returned rows means that rule passes**. All configured rules must return zero violations for the candidate to pass. Some rules already use graph paths, such as temporal-cycle and connectivity checks. Additional traversal algorithms or graph-analysis methods could extend verification; the current implementation uses the bundled Cypher rules, without a separate graph-algorithm optimization stage.

## Setup

Run the following commands in PowerShell from the repository root.

### Install dependencies

Use Python 3.10 or later and a Neo4j server supporting the Cypher syntax used in the bundled queries, including `CALL (...)` subqueries. The repository's schema metadata records a Neo4j 5.27 Aura server. A hosted Neo4j instance at `neo4j.io` can supply the connection details.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The graph workflow needs a Neo4j database and an OpenAI API key. The text-plan workflow needs the model configuration but does not connect to Neo4j. Choose a model available to your API account that supports the Responses API and the configured reasoning and output-format settings.

### Create local configuration

The project keeps two configuration files with different purposes:

- [`config.example.json`](config.example.json) is the publishable template. It contains placeholders, without personal credentials or a real instance address.
- `config.json` is your private runtime configuration. It is ignored by Git and should remain local.

For manual setup, copy the template to a new `config.json` and replace its placeholders with your own values. Keep the template free of credentials and preserve any existing private configuration. Alternatively, use the helper below to create the local file.

Replace the placeholders with your connection details and model ID:

```powershell
.\.venv\Scripts\python.exe scripts\create_neo4j_config.py `
  --uri "neo4j+s://YOUR_INSTANCE.databases.neo4j.io" `
  --username "neo4j" `
  --database "YOUR_DATABASE_NAME" `
  --graph-id "love_story" `
  --openai-name "NarrativeAPI" `
  --model "YOUR_MODEL_ID" `
  --reasoning-effort "low" `
  --letter-count 3 `
  --max-neighbor-nodes 10 `
  --max-rounds 3 `
  --inactivity-patience 2
```

This helper prompts for the Neo4j password and OpenAI API key and writes `config.json`. It can alternatively read `NEO4J_PASSWORD` and `OPENAI_API_KEY` from the environment **during configuration creation**. The runtime scripts read credentials from `config.json`. The helper refuses to overwrite an existing file unless `--force` is explicitly supplied. Keep the local credentials private; `config.json` is already ignored by Git.

| Configuration field | Meaning |
| --- | --- |
| `uri` | Neo4j connection URI; graph operations use the Neo4j driver. |
| `username`, `password` | Neo4j authentication credentials. |
| `database` | Actual database name selected on the server; use the value supplied by your instance. |
| `graph_id` | Story namespace inside that database, shared by all graph stages. It must start with an English letter and contain only English letters, digits, `_`, or `-`. |
| `model` | API model ID used for planning, proposals, judging, and prose generation. |
| `reasoning_effort` | Reasoning effort passed to the model; use a value supported by that model. |
| `letter_count` | Number of letters requested when creating a new textual plan or graph skeleton; default `3`. |
| `max_neighbor_nodes` | Maximum randomly sampled one-hop neighbors for each improvement proposal; default `10`. |
| `max_rounds` | Maximum improvement rounds; default `3`. |
| `inactivity_patience` | Consecutive attempts without acceptance before a target becomes inactive; default `2`. |
| `openai.name` | Required descriptive name for the API configuration; it does not select the model or account. |
| `openai.api_key` | Credential used for model requests. |
| `openai.base_url` | HTTPS API endpoint; the helper sets `https://api.openai.com/v1`. |
| `openai.timeout_seconds` | Timeout for an individual model request; default `120` seconds. |
| `openai.max_retries` | SDK retries for shared model sessions and text-plan generation; default `2`. The graph prose writer instead manages its own three-attempt budget per letter. |

`letter_count`, `max_neighbor_nodes`, `max_rounds`, and `inactivity_patience` must be positive integers. `openai.max_retries` may be zero. The timeout is a request timeout, rather than a total runtime limit for the improvement loop.

An `instance_id` identifies a hosted instance and is distinct from both `database` and `graph_id`. Additional fields such as `instance_id`, `query_api_url`, and `mcp_url` may appear in a local configuration, but the workflows documented here do not read them. They do not need to be added for these commands.

Prepare `overview.txt` as a UTF-8 English story overview describing the characters, relationships, intended developments, and ending. Both planning routes use this overview and the topic passed on the command line.

## Run the project

The text-plan and graph workflows are independent: the graph skeleton is generated from the topic and overview, rather than from the textual `plan.txt`. Use the same inputs and letter count when comparing them.

### 1. Create a textual plan

```powershell
.\.venv\Scripts\python.exe direct_loop_with_plan_letters_generator.py plan --topic "True love between John and Julia, John's betrayal, and Maria's calculated scheme to separate them and marry John for his wealth." --overview-file overview.txt
```

Creates a structured story plan and prints its path: `outputs\direct_loop_with_plan_letters_generator_<timestamp>\plan.txt`. Despite its `.txt` extension, the file contains JSON. This step neither writes final letters nor creates a Neo4j graph.

### 2. Generate letters from the textual plan

Replace `<timestamp>` with the actual directory printed by step 1:

```powershell
.\.venv\Scripts\python.exe direct_loop_with_plan_letters_generator.py letters "outputs\direct_loop_with_plan_letters_generator_<timestamp>\plan.txt"
```

Reads the saved plan and writes `text_plan_letters.txt` in the same run directory. Rerunning with the same plan resumes after the last saved letter. The saved plan determines the letter count, even if `letter_count` in the configuration changes later.

### 3. Create the graph skeleton

```powershell
.\.venv\Scripts\python.exe story_skeleton_generator.py --topic "True love between John and Julia, John's betrayal, and Maria's calculated scheme to separate them and marry John for his wealth." --overview-file overview.txt
```

Creates and validates the initial graph under the configured `graph_id`, using `letter_count`. It writes a JSON generation/validation log to `outputs\<graph_id>_story_skeleton_<timestamp>.json` and prints that path.

Larger stories can require another invocation when the model fails to satisfy the full contract. Each invocation already allows one repair turn for an invalid skeleton. Failed graph transactions are rolled back; retrying does not guarantee success. Once the graph exists, this command refuses to recreate it. Generate the skeleton once per story, then continue with improvement. Use a new `graph_id` for a separate story.

### 4. Run the full graph-improvement loop

```powershell
$env:RUN_FULL_IMPROVEMENT_LOOP_INTEGRATION = "1"
try {
    .\.venv\Scripts\python.exe -m unittest tests.test_literary_graph_evaluation.TestLiveFullImprovementLoop -v
}
finally {
    Remove-Item Env:RUN_FULL_IMPROVEMENT_LOOP_INTEGRATION -ErrorAction SilentlyContinue
}
```

The environment variable enables the live integration entry point; otherwise the test is skipped. The Python command runs the real proposal, Cypher verification, judging, and promotion loop against the configured story. Accepted changes update the main Neo4j graph. The `finally` block removes the enabling variable afterward.

This command makes real model requests and database writes. It uses `max_rounds`, `inactivity_patience`, and `max_neighbor_nodes` from the configuration and prints the CSV report path under `outputs\`. The CSV records operations, rule outcomes, scores, transfers, and final run status; exceptions are also logged to a separate text file when they occur. Rerunning continues from the current graph with a fresh loop run. A successful test result does not require that any proposal was accepted.

### 5. Generate letters from the graph

```powershell
.\.venv\Scripts\python.exe letter_generator.py
```

Reads the current graph selected by `graph_id` and writes the final letters to `outputs\garph_letters.txt` (the filename currently uses this spelling). The graph's existing `Letter` nodes determine the count and order. To use the improved story, run this after step 4.

This writer resumes from the completed prefix in that file. For a different graph, or to regenerate prose after further graph changes, first preserve the old file outside that output path; otherwise it will be treated as already generated content.

## Tests

Run the offline suite without credentials or a local `config.json`:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Live tests are skipped unless their individual `RUN_*_INTEGRATION` environment
variable is set to `1`. For the connection-only Neo4j test, use
`RUN_NEO4J_CONNECTION_INTEGRATION=1`. Live tests require your private configuration
and may make billable model requests or write to the configured database, as
described by each test's skip message. GitHub Actions runs the offline suite on
Windows and Linux with Python 3.10 and 3.12.

## Main files

| File | Role |
| --- | --- |
| `direct_loop_with_plan_letters_generator.py` | Text-plan creation and direct letter generation. |
| `story_skeleton_generator.py` | Initial graph generation, repair, and transactional validation. |
| `narrative_graph_improver.py` | Graph access, local contexts, proposal contracts, trial graphs, validation, and promotion. |
| `literary_graph_evaluation.py` | Before/after literary judging and the multi-round improvement loop. |
| `letter_generator.py` | Prose generation from the current narrative graph. |
| `openai_client.py` | Shared model configuration and Responses API sessions. |
| `narrative_planning_contract.py` | Shared narrative constraints for planning and writing. |
| `improvement_csv_log.py` | Improvement-event CSV and exception logging. |
| `db_schema.json` | Allowed graph entities, properties, and relationship contracts. |
| `narrative_validation_rules.json` | Executable Cypher rules for narrative consistency. |
| `scripts/create_neo4j_config.py` | Local configuration creation. |
| `scripts/build_validation_queries.py` | Maintenance utility that checks and rewrites the validation-rule bundle; ordinary runs use the existing bundle. |
| `tests/` | Automated checks, including explicitly enabled live integration tests. |
| `outputs/` | Generated plans, letters, and run logs. |
| `test_outputs/` | Historical, read-only output archive; do not regenerate or modify it during routine work. |
