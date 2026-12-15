"""Create the ignored local Neo4j and OpenAI configuration file."""

import argparse
from getpass import getpass
import json
import os
from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "config.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a local JSON configuration for Neo4j and OpenAI."
    )
    parser.add_argument(
        "--uri",
        default="neo4j+s://YOUR_INSTANCE.databases.neo4j.io",
    )
    parser.add_argument("--username", default="neo4j")
    parser.add_argument("--database", default="neo4j")
    parser.add_argument("--openai-name", default="NarrativeAPI")
    parser.add_argument("--model", required=True, help="Model ID available to your API account.")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--max-neighbor-nodes", type=int, default=10)
    parser.add_argument("--letter-count", type=int, default=3)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--inactivity-patience", type=int, default=2)
    parser.add_argument(
        "--graph-id",
        required=True,
        help="Unique graph namespace used by the whole project.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing local configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output.resolve()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", args.graph_id):
        raise SystemExit("--graph-id must start with an English letter and contain only letters, digits, _ or -")
    if not args.model.strip():
        raise SystemExit("--model cannot be empty")
    if args.max_neighbor_nodes < 1:
        raise SystemExit("--max-neighbor-nodes must be at least 1")
    for name in ("letter_count", "max_rounds", "inactivity_patience"):
        if getattr(args, name) < 1:
            raise SystemExit(f"--{name.replace('_', '-')} must be at least 1")

    if output_path.exists() and not args.force:
        raise SystemExit(
            f"Config already exists: {output_path}\n"
            "Use --force only when you intend to replace it."
        )

    password = os.getenv("NEO4J_PASSWORD") or getpass("Neo4j password: ")
    if not password:
        raise SystemExit("Neo4j password cannot be empty")
    api_key = (os.getenv("OPENAI_API_KEY") or getpass("OpenAI API key: ")).strip()
    if not api_key:
        raise SystemExit("OpenAI API key cannot be empty")

    config = {
        "uri": args.uri,
        "username": args.username,
        "password": password,
        "database": args.database,
        "graph_id": args.graph_id,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "max_neighbor_nodes": args.max_neighbor_nodes,
        "letter_count": args.letter_count,
        "max_rounds": args.max_rounds,
        "inactivity_patience": args.inactivity_patience,
        "openai": {
            "name": args.openai_name,
            "api_key": api_key,
            "base_url": "https://api.openai.com/v1",
            "timeout_seconds": 120,
            "max_retries": 2,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Created local Neo4j and OpenAI config: {output_path}")


if __name__ == "__main__":
    main()
