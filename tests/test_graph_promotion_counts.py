"""Count both namespaces at promotion without extra database reads."""

import unittest
from unittest.mock import MagicMock, patch

from narrative_graph_improver import GraphEntityNotFoundError, NarrativeGraphRepository


class TestGraphPromotionCounts(unittest.TestCase):
    def setUp(self):
        self.driver = MagicMock()
        self.repository = NarrativeGraphRepository(self.driver, "database", "story")
        self.transaction = MagicMock()
        session = self.driver.session.return_value.__enter__.return_value
        session.execute_write.side_effect = lambda callback: callback(self.transaction)
        self.counts = {
            "source_node_count": 3, "source_relationship_count": 4,
            "node_count": 5, "relationship_count": 7,
        }
        self.transaction.run.return_value.single.return_value = self.counts

    def test_both_graph_counts_are_read_once_before_source_replacement(self):
        source = {"nodes": [{"id": "C1"}], "relationships": []}
        temporary = {"nodes": [{"id": "C1"}, {"id": "E1"}], "relationships": []}
        with patch.object(self.repository, "get_graph_snapshot", side_effect=[source, temporary]) as snapshot:
            result = self.repository.promote_temporary_graph(expected_source_snapshot=source)

        self.assertEqual((result.source_node_count, result.source_relationship_count), (3, 4))
        self.assertEqual((result.node_count, result.relationship_count), (5, 7))
        # One count query, then delete source, rename relationships, rename nodes.
        calls = self.transaction.run.call_args_list
        self.assertEqual(len(calls), 4)
        count_query = calls[0].args[0]
        self.assertIn("count(DISTINCT source)", count_query)
        self.assertIn("count(DISTINCT source_relationship)", count_query)
        self.assertIn("count(DISTINCT node)", count_query)
        self.assertIn("count(DISTINCT relationship)", count_query)
        self.assertEqual(calls[0].kwargs, {"source_graph_id": "story", "temporary_graph_id": "story_temp"})
        self.assertIn("DETACH DELETE", calls[1].args[0])
        self.assertEqual(snapshot.call_count, 2)  # Existing concurrency and nonempty guards only.
        self.driver.execute_query.assert_not_called()

    def test_disappearing_temporary_graph_stops_before_source_deletion(self):
        self.counts["node_count"] = 0
        with patch.object(self.repository, "get_graph_snapshot", return_value={"nodes": [{"id": "C1"}]}):
            with self.assertRaises(GraphEntityNotFoundError):
                self.repository.promote_temporary_graph()
        self.assertEqual(self.transaction.run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
