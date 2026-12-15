"""Initial integration tests for the Neo4j narrative database."""

import json
import os
from pathlib import Path
import unittest

import truststore
from neo4j import GraphDatabase

# Use the Windows certificate store while keeping TLS verification enabled.
truststore.inject_into_ssl()

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"


@unittest.skipUnless(
    os.getenv("RUN_NEO4J_CONNECTION_INTEGRATION") == "1",
    "Set RUN_NEO4J_CONNECTION_INTEGRATION=1 for a real Neo4j connection.",
)
class TestInitialNeo4jMethods(unittest.TestCase):
    """Connection and basic-query tests; add new initial tests to this class."""

    @classmethod
    def setUpClass(cls) -> None:
        try:
            config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            uri = config["uri"]
            username = config["username"]
            password = config["password"]
            cls.database = config["database"]
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            raise unittest.SkipTest(f"Invalid config.json: {exc}") from exc

        cls.driver = GraphDatabase.driver(
            uri,
            auth=(username, password),
        )
        cls.driver.verify_connectivity()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.driver.close()

    def test_connection_returns_ok(self) -> None:
        with self.driver.session(database=self.database) as session:
            result = session.run(
                "RETURN $message AS message",
                message="Connection is OK",
            )

            self.assertEqual(result.single()["message"], "Connection is OK")


if __name__ == "__main__":
    unittest.main()
