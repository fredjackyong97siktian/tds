import json
import unittest
from unittest.mock import Mock, patch

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app import db as database, repositories as repo
from app.location_scope import clause, selected_location
from app.services import detection_analysis, transaction_assignment_store


def scoped_db(location=2):
    db = Mock()
    db.info = {"view_location_id": location}
    db.execute.return_value.mappings.return_value.first.return_value = {"total": 0}
    db.execute.return_value.scalar.return_value = 0
    db.execute.return_value.mappings.return_value.all.return_value = []
    return db


class LocationScopeTests(unittest.TestCase):
    def test_worker_sessions_and_invalid_values_never_get_implicit_scope(self):
        self.assertEqual(clause(Mock()), "")
        for value in (None, "2", "2 or 1=1", -1, True):
            self.assertIsNone(selected_location(scoped_db(value)))

    def test_request_scope_is_validated_without_conflicting_with_path_location(self):
        app = FastAPI()

        @app.get("/locations/{location_id}")
        def endpoint(location_id: int, db=Depends(database.get_transaction_db)):
            return {"path": location_id, "scope": selected_location(db)}

        with patch.object(database, "TransactionalSessionLocal", side_effect=lambda: scoped_db(None)):
            client = TestClient(app)
            self.assertEqual(client.get("/locations/3?location_id=2").json(), {"path": 3, "scope": 2})
            self.assertEqual(client.get("/locations/3").json(), {"path": 3, "scope": None})
            for invalid in ("0", "-1", "bad", "2%20or%201=1", "99999999999999999"):
                self.assertEqual(client.get(f"/locations/3?location_id={invalid}").status_code, 422)

    def test_collections_and_counts_are_scoped_in_sql_before_pagination(self):
        calls = [repo.list_triggers, repo.list_thief_alerts, repo.get_unchecked_thief_alert_count,
                 repo.list_locations, repo.list_pending_grouping_batches, repo.list_running_grouping_batches,
                 repo.list_recent_grouping_batches, repo.count_recent_grouping_batches,
                 repo.list_sessions, repo.count_sessions, repo.list_filter_confidence_results,
                 repo.count_filter_confidence_results, repo.list_script_runs, repo.count_script_runs,
                 repo.list_script_run_issues, repo.list_video_assets]
        for call in calls:
            with self.subTest(call=call.__name__):
                db = scoped_db()
                with patch.object(repo, "_fetch_all_dicts", return_value=[]), patch.object(repo, "_column_exists", return_value=False):
                    call(db)
                for execution in db.execute.call_args_list:
                    sql = str(execution.args[0])
                    self.assertIn("= 2", sql)
                    if "limit :limit" in sql:
                        self.assertLess(sql.index("= 2"), sql.rindex("limit :limit"))

    def test_frame_list_and_count_share_location_parameter(self):
        for call in (repo.list_trigger_frame_assets, repo.count_trigger_frame_assets):
            db = scoped_db()
            with patch.object(repo, "_fetch_all_dicts", return_value=[]):
                call(db, location_id=3)
            self.assertEqual(db.execute.call_args.args[1]["location_id"], 2)

    def test_dashboard_aggregates_and_monthly_costs_use_location(self):
        for call, kwargs in ((repo.get_dashboard_activity_timeseries, {}),
                             (repo.get_customer_group_type_breakdown, {}),
                             (repo.get_dashboard_session_stats, {"month": "2026-12"}),
                             (repo.get_current_month_script_run_cost_summary, {})):
            with self.subTest(call=call.__name__):
                db = scoped_db()
                with patch.object(repo, "_fetch_all_dicts", return_value=[]), patch.object(repo, "_script_run_has_cost_columns", return_value=True):
                    call(db, **kwargs)
                for execution in db.execute.call_args_list:
                    self.assertIn("location_id = 2", str(execution.args[0]))

    def test_script_runs_resolve_location_from_session_trigger_or_payload(self):
        expression = repo._script_run_location_expression()
        self.assertIn("scope_session.location_id", expression)
        self.assertIn("scope_trigger.location_id", expression)
        self.assertIn("$.location_id", expression)

    def test_issue_rows_and_counts_share_location_scope(self):
        db = scoped_db()
        with patch.object(repo, "is_worker_paused", return_value=False):
            detection_analysis.list_issues(db)
        self.assertTrue(all("location_id = 2" in str(c.args[0]) for c in db.execute.call_args_list))
        db = scoped_db()
        with patch.object(repo, "_fetch_all_dicts", return_value=[]):
            transaction_assignment_store.list_unresolved(db)
        sql = str(db.execute.call_args.args[0])
        self.assertIn("location_id = 2", sql)
        self.assertLess(sql.index("location_id = 2"), sql.index("limit :limit"))

    def test_location_periods_inherit_globals_but_not_another_stores_overrides(self):
        global_period = {"id": 1, "period_code": "afternoon", "location_id": None}
        other_store = {"id": 2, "period_code": "morning", "location_id": 3}
        with patch.object(repo, "_fetch_all_dicts", return_value=[global_period, other_store]):
            rows = repo.list_filter_time_periods(scoped_db())
        self.assertEqual([(r["period_code"], r["location_id"]) for r in rows], [("afternoon", 2)])

    def test_local_periods_replace_global_periods_in_selected_store_only(self):
        rows = [{"id": 1, "period_code": "global", "location_id": None},
                {"id": 2, "period_code": "local", "location_id": 2}]
        with patch.object(repo, "_fetch_all_dicts", return_value=rows):
            self.assertEqual(repo.list_filter_time_periods(scoped_db()), [rows[1]])

    def test_first_store_schedule_edit_copies_other_global_periods(self):
        db = scoped_db()
        db.execute.return_value.rowcount = 1
        with patch.object(repo, "_fetch_one_dict", return_value={}):
            repo.upsert_filter_time_period(db, {"location_id": 2, "period_code": "afternoon",
                "label": "Afternoon", "start_time": "12:00:00", "end_time": "17:00:00",
                "selected": True, "metadata": {"weekdays": [5, 6]}})
        copy = db.execute.call_args_list[1]
        self.assertIn("from tds_filter_time_period where location_id is null", str(copy.args[0]))
        self.assertEqual(copy.args[1]["location"], 2)
        updated = db.execute.call_args_list[2].args[1]
        self.assertEqual(json.loads(updated["metadata"])["weekdays"], [5, 6])
