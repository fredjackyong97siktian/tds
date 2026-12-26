from contextlib import ExitStack
from datetime import datetime, timezone
import json
import unittest
from unittest.mock import Mock, patch

from app import repositories
from app.services import period_weekdays as weekly, workflow_service as workflow


def period(**kwargs):
    return {"id": 1, "period_code": "afternoon", "location_id": None, "selected": True,
            "start_time": "12:00:00", "end_time": "17:00:00", **kwargs}


class WeeklyPeriodTests(unittest.TestCase):
    def test_legacy_selected_period_keeps_all_seven_days(self):
        for day in range(7):
            self.assertTrue(weekly.enabled_on(period(), datetime(2026, 12, 21 + day)))

    def test_weekend_only_afternoon_skips_monday_through_friday(self):
        p = period(metadata={"weekdays": [5, 6]})
        for day in range(7):
            self.assertEqual(weekly.enabled_on(p, datetime(2026, 12, 21 + day)), day >= 5)

    def test_empty_weekdays_and_master_disabled_never_run(self):
        for p in (period(metadata={"weekdays": []}), period(selected=False, metadata={"weekdays": [5, 6]})):
            self.assertFalse(weekly.enabled_on(p, datetime(2026, 12, 26)))

    def test_string_metadata_and_unrelated_metadata_are_supported(self):
        self.assertTrue(weekly.enabled_on(period(metadata=json.dumps({"weekdays": [5], "custom": "kept"})), datetime(2026, 12, 26)))
        self.assertTrue(weekly.enabled_on(period(metadata={"custom": "kept"}), datetime(2026, 12, 26)))

    def test_invalid_days_rejected_before_database_write(self):
        for days in ("weekend", None, [-1], [7], [True], [1.5], ["5"]):
            with self.subTest(days=days):
                db = Mock()
                with self.assertRaises(ValueError):
                    repositories.upsert_filter_time_period(db, period(metadata={"weekdays": days}))
                db.execute.assert_not_called()
                self.assertFalse(weekly.enabled_on(period(metadata={"weekdays": days}), datetime(2026, 12, 26)))

    def test_scheduler_uses_completed_window_start_day(self):
        p = period(metadata={"weekdays": [5, 6]})
        for now, enabled in ((datetime(2026, 12, 25, 17, 1), False), (datetime(2026, 12, 26, 17, 1), True)):
            self.assertEqual(workflow._selected_grouping_periods_for_location([p], 2, now=now), [p] if enabled else [])
            self.assertEqual(workflow._unselected_grouping_periods_for_location([p], 2, now=now), [] if enabled else [p])

    def test_overnight_friday_period_closes_saturday_but_belongs_to_friday(self):
        p = period(start_time="21:00:00", end_time="00:00:00", metadata={"weekdays": [4]})
        now = datetime(2026, 12, 26, 0, 1)
        self.assertEqual(workflow._last_completed_period_window(p, now=now),
                         (datetime(2026, 12, 25, 21), datetime(2026, 12, 26)))
        self.assertEqual(workflow._selected_grouping_periods_for_location([p], 2, now=now), [p])

    def test_utc_input_is_converted_before_selecting_window_day(self):
        p = period(start_time="21:00:00", end_time="00:00:00", metadata={"weekdays": [4]})
        utc = datetime(2026, 12, 25, 16, 1, tzinfo=timezone.utc)
        self.assertEqual(workflow._selected_grouping_periods_for_location([p], 2, now=utc), [p])

    def test_location_override_still_takes_precedence(self):
        global_period = period(metadata={"weekdays": [5, 6]})
        local = period(id=2, location_id=2, metadata={"weekdays": []})
        now = datetime(2026, 12, 26, 17, 1)
        self.assertEqual(workflow._selected_grouping_periods_for_location([global_period, local], 2, now=now), [])
        self.assertEqual(workflow._selected_grouping_periods_for_location([global_period, local], 3, now=now), [global_period])

    def test_scheduled_worker_does_not_prepare_disabled_weekday(self):
        db = Mock()
        p = period(metadata={"weekdays": [5, 6]})
        with patch.object(repositories, "list_filter_time_periods", return_value=[p]), \
             patch.object(repositories, "list_locations", return_value=[{"id": 2}]), \
             patch.object(workflow, "_time_period_now", return_value=datetime(2026, 12, 25, 17, 1)), \
             patch.object(repositories, "get_grouping_batch_by_window", return_value=None), \
             patch.object(repositories, "create_grouping_batch", return_value={"id": 1}) as create, \
             patch.object(repositories, "list_ready_trigger_frame_assets_in_window", return_value=[]), \
             patch.object(workflow, "_link_ready_triggers_into_batch", return_value=0), \
             patch.object(repositories, "update_grouping_batch"):
            self.assertEqual(workflow.prepare_due_grouping_batches(db), [])
        self.assertEqual(create.call_args.kwargs["status"], "avoid")

    def test_scheduled_worker_prepares_enabled_weekend(self):
        p = period(metadata={"weekdays": [5, 6]})
        with ExitStack() as stack:
            for name, value in (("list_filter_time_periods", [p]), ("list_locations", [{"id": 2}]),
                                ("get_grouping_batch_by_window", None), ("create_grouping_batch", {"id": 7}),
                                ("requeue_incomplete_trigger_frame_assets_in_window", 0),
                                ("has_pending_trigger_frame_retrieval_in_window", False),
                                ("list_ready_trigger_frame_assets_in_window", [{"trigger_id": 8, "trigger_time": datetime(2026, 12, 26, 13)}]),
                                ("upsert_grouping_item", None)):
                stack.enter_context(patch.object(repositories, name, return_value=value))
            stack.enter_context(patch.object(workflow, "_time_period_now", return_value=datetime(2026, 12, 26, 17, 1)))
            stack.enter_context(patch.object(repositories, "reset_all_issue_frame_assets_within_periods", return_value=0))
            stack.enter_context(patch.object(workflow, "_filter_motion_sensor_ready_assets", side_effect=lambda db, rows: rows))
            stack.enter_context(patch.object(workflow, "_grouping_frames_per_trigger", return_value=6))
            stack.enter_context(patch.object(workflow, "_frame_urls_from_trigger_frame_asset", return_value=[]))
            self.assertEqual(workflow.prepare_due_grouping_batches(Mock()), [{"id": 7}])
