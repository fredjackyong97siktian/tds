import unittest
from unittest.mock import Mock, patch

from app import repositories


class GroupingTableOrderTests(unittest.TestCase):
    def test_all_statuses_are_paginated_by_id_desc_not_finish_time(self):
        db = Mock()
        db.info = {"view_location_id": 2}
        with patch.object(repositories, "_fetch_all_dicts", return_value=[]):
            repositories.list_recent_grouping_batches(db, limit=20, offset=40)
        sql = str(db.execute.call_args.args[0])
        self.assertIn("order by id desc", sql)
        self.assertNotIn("where status in", sql)
        self.assertNotIn("order by coalesce", sql)
        self.assertIn("location_id = 2", sql)
        self.assertLess(sql.index("order by id desc"), sql.index("limit :limit offset :offset"))
        self.assertEqual(db.execute.call_args.args[1], {"limit": 20, "offset": 40})

    def test_pagination_total_includes_pending_and_running_rows(self):
        db = Mock()
        db.info = {"view_location_id": 2}
        db.execute.return_value.mappings.return_value.first.return_value = {"total": 25}
        self.assertEqual(repositories.count_recent_grouping_batches(db), 25)
        sql = str(db.execute.call_args.args[0])
        self.assertNotIn("status in", sql)
        self.assertIn("location_id = 2", sql)
