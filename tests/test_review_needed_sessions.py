import unittest
from unittest.mock import Mock, patch

from app import repositories
from app.routers import sessions


class ReviewNeededSessionsTests(unittest.TestCase):
    def test_list_and_count_filter_completed_insufficient_evidence_before_pagination(self):
        db = Mock()
        db.execute.return_value.mappings.return_value.all.return_value = []
        db.execute.return_value.mappings.return_value.first.return_value = {"total": 21}
        with patch.object(repositories, "_column_exists", return_value=False):
            repositories.list_sessions(db, limit=10, offset=20, review_needed=True)
            self.assertEqual(repositories.count_sessions(db, review_needed=True), 21)
        for call in db.execute.call_args_list:
            sql = str(call.args[0])
            self.assertIn(repositories._session_review_needed_clause(), sql)
            self.assertIn("s.status = 'need_review'", sql)
            self.assertIn("= 'success'", sql)
            self.assertIn("= 'insufficient_evidence'", sql)
        listing = str(db.execute.call_args_list[0].args[0])
        self.assertLess(listing.index("insufficient_evidence"), listing.index("limit :limit"))
        self.assertEqual(db.execute.call_args_list[0].args[1]["offset"], 20)

    def test_normal_session_counts_do_not_apply_review_filter(self):
        db = Mock()
        db.execute.return_value.mappings.return_value.first.return_value = {"total": 2}
        repositories.count_sessions(db, status="detected")
        sql, params = db.execute.call_args.args
        self.assertNotIn("insufficient_evidence", str(sql))
        self.assertEqual(params["status"], "detected")

    def test_routes_forward_review_flag(self):
        with patch.object(repositories, "list_sessions", return_value=[]) as listing, \
             patch.object(repositories, "count_sessions", return_value=4) as counting:
            self.assertEqual(sessions.list_sessions(limit=10, offset=10, review_needed=True, db=Mock()), [])
            self.assertEqual(sessions.count_sessions(review_needed=True, db=Mock()), {"total": 4})
        self.assertTrue(listing.call_args.kwargs["review_needed"])
        self.assertTrue(counting.call_args.kwargs["review_needed"])
