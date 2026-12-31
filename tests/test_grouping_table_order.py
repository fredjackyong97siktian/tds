import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, patch
from fastapi import HTTPException

from app import repositories
from app.routers import filtering


class GroupingTableOrderTests(unittest.TestCase):
    def test_list_and_count_apply_same_overlap_bounds_before_pagination(self):
        start, end = datetime(2026, 12, 30, 21), datetime(2026, 12, 31, 5)
        db = Mock()
        db.info = {"view_location_id": 2}
        db.execute.return_value.mappings.return_value.first.return_value = {"total": 2}
        with patch.object(repositories, "_fetch_all_dicts", return_value=[]):
            repositories.list_recent_grouping_batches(db, start_time=start, end_time=end, offset=20)
        repositories.count_recent_grouping_batches(db, start_time=start, end_time=end)
        for call in db.execute.call_args_list:
            sql, params = call.args
            self.assertIn("window_end > :filter_start_time", str(sql))
            self.assertIn("window_start < :filter_end_time", str(sql))
            self.assertIn("location_id = 2", str(sql))
            self.assertEqual(params["filter_start_time"], start)
            self.assertEqual(params["filter_end_time"], end)
            if "limit :limit" in str(sql):
                self.assertLess(str(sql).index("window_end >"), str(sql).index("limit :limit"))

    def test_one_sided_ranges_and_invalid_bounds(self):
        start = datetime(2026, 12, 31, 12)
        sql, params = repositories._grouping_result_time_filters(start, None)
        self.assertIn("window_end >", sql)
        self.assertNotIn("window_start <", sql)
        self.assertEqual(params, {"filter_start_time": start})
        sql, params = repositories._grouping_result_time_filters(None, start)
        self.assertIn("window_start <", sql)
        self.assertNotIn("window_end >", sql)
        for bounds in ((start, start), (start, datetime(2026, 12, 30)), (start.replace(tzinfo=timezone.utc), None)):
            with self.assertRaises(ValueError):
                repositories._grouping_result_time_filters(*bounds)

    def test_routes_forward_same_range_and_reject_reversed_ranges(self):
        db = Mock()
        start, end = datetime(2026, 12, 30), datetime(2026, 12, 31)
        with patch.object(repositories, "list_pending_grouping_batches", return_value=[]), \
             patch.object(repositories, "list_running_grouping_batches", return_value=[]), \
             patch.object(repositories, "list_recent_grouping_batches", return_value=[]) as listing, \
             patch.object(repositories, "count_recent_grouping_batches", return_value=3) as counting:
            filtering.list_grouping_batches(db=db, start_time=start, end_time=end)
            self.assertEqual(filtering.count_recent_grouping_batches(db=db, start_time=start, end_time=end), {"total": 3})
        self.assertEqual(listing.call_args.kwargs["start_time"], start)
        self.assertEqual(listing.call_args.kwargs["end_time"], end)
        self.assertEqual(counting.call_args.kwargs, {"start_time": start, "end_time": end})
        for route in (filtering.list_grouping_batches, filtering.count_recent_grouping_batches):
            with self.assertRaises(HTTPException) as caught:
                route(db=db, start_time=end, end_time=start)
            self.assertEqual(caught.exception.status_code, 422)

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
