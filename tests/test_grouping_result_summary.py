from copy import deepcopy
import json
import unittest
from unittest.mock import Mock, patch

from app.services import grouping_result_summary as summary
from app import repositories


class GroupingSummaryTests(unittest.TestCase):
    def refresh(self, rows, *, excluded=(), grouped=(), references=(4,)):
        with patch.object(repositories, "list_grouping_summary_refresh_candidates", return_value=rows) as candidates, \
             patch.object(repositories, "list_confirmed_non_customer_trigger_ids", return_value=set(excluded)) as people, \
             patch.object(repositories, "list_completed_grouping_trigger_ids", return_value=set(grouped)), \
             patch.object(repositories, "save_grouping_result_display") as save:
            changed = summary.refresh_for_triggers(Mock(), set(references))
        return changed, candidates, people, save

    def test_completed_later_group_and_non_customer_are_excluded_from_saved_count(self):
        rows = [{"id": 1, "result_payload": {"groups": [{"entry": [1], "exit": [2]}], "unknown": [3, 4, 5]}}]
        original = deepcopy(rows)
        changed, candidates, people, save = self.refresh(rows, excluded=[3], grouped=[4])
        self.assertEqual(changed, 1)
        candidates.assert_called_once()
        people.assert_called_once()
        display = save.call_args.args[2]
        self.assertEqual(display["unknown_count"], 1)
        self.assertEqual(display["unknown_trigger_ids"], [5])
        self.assertEqual(display["resolved_trigger_ids"], [4])
        self.assertEqual(display["excluded_non_customer_trigger_ids"], [3])
        self.assertEqual(rows, original)

    def test_old_and_new_batches_updated_in_one_event(self):
        rows = [{"id": 1, "result_payload": {"unknown": [4]}},
                {"id": 2, "result_payload": {"groups": [{"entry": [4], "exit": [5]}], "unknown": [6]}}]
        _, _, _, save = self.refresh(rows, grouped=[4, 5])
        self.assertEqual([c.args[2]["unknown_count"] for c in save.call_args_list], [0, 1])

    def test_saved_and_legacy_non_customer_exclusions_are_preserved(self):
        rows = [{"id": 1, "result_payload": {"unknown": [3, 4, 5], "excluded_non_customer_trigger_ids": [3],
                "diagnostics": {"expand": {"excluded_non_customer_trigger_ids": [4]}}}}]
        _, _, _, save = self.refresh(rows)
        self.assertEqual(save.call_args.args[2]["unknown_trigger_ids"], [5])

    def test_repeat_event_does_not_write_unchanged_metadata(self):
        row = {"id": 1, "result_payload": {"unknown": [4]}}
        _, _, _, save = self.refresh([row])
        row["result_payload"]["result_display"] = save.call_args.args[2]
        changed, _, _, save = self.refresh([row])
        self.assertEqual(changed, 0)
        save.assert_not_called()

    def test_rerun_removing_group_restores_original_unknown_count(self):
        row = {"id": 1, "result_payload": {"unknown": [4]}}
        _, _, _, save = self.refresh([row], grouped=[4])
        row["result_payload"]["result_display"] = save.call_args.args[2]
        _, _, _, save = self.refresh([row], grouped=[])
        self.assertEqual(save.call_args.args[2]["unknown_count"], 1)

    def test_empty_references_do_not_query(self):
        _, candidates, people, save = self.refresh([], references=[])
        candidates.assert_not_called()
        people.assert_not_called()
        save.assert_not_called()

    def test_refresh_failure_does_not_fail_successful_grouping(self):
        db = Mock()
        with patch.object(repositories, "list_grouping_summary_refresh_candidates", side_effect=RuntimeError("offline")), \
             self.assertLogs(summary.logger, level="ERROR"):
            self.assertEqual(summary.refresh_for_triggers(db, {4}), 0)
        db.rollback.assert_called_once()

    def test_batch_completion_refreshes_relevant_references(self):
        payload = {"unknown": [3], "groups": [{"entry": [1], "exit": [2]}]}
        with patch.object(summary, "refresh_for_triggers") as refresh:
            summary.refresh_completed_batch(Mock(), {"result_payload": json.dumps(payload)})
        self.assertEqual(refresh.call_args.args[1], {1, 2, 3})

    def test_trigger_references_are_distinct_and_support_object_ids(self):
        self.assertEqual(summary.result_trigger_ids({"groups": [{"entry": [1], "exit": [2]}],
            "open_entries": [{"trigger_id": 3}], "unknown": [4, 4, {"id": 5}, "bad", None]}), {1, 2, 3, 4, 5})

    def test_table_read_has_no_person_or_membership_recalculation(self):
        db = Mock()
        rows = [{"result_payload": {"unknown": [4], "result_display": {"unknown_count": 0}}}]
        with patch.object(repositories, "_fetch_all_dicts", return_value=rows), \
             patch.object(repositories, "list_confirmed_non_customer_trigger_ids") as people, \
             patch.object(repositories, "list_completed_grouping_trigger_ids") as grouped, \
             patch.object(summary, "refresh_for_triggers") as refresh:
            self.assertEqual(repositories.list_recent_grouping_batches(db), rows)
        people.assert_not_called()
        grouped.assert_not_called()
        refresh.assert_not_called()
        self.assertEqual(db.execute.call_count, 1)

    def test_batch_success_update_triggers_refresh_but_running_checkpoint_does_not(self):
        for status in ("running", "success"):
            batch = {"id": 7, "status": status, "result_payload": {"unknown": [4]}}
            with patch.object(repositories, "get_grouping_batch", return_value=batch), \
                 patch.object(summary, "refresh_completed_batch") as refresh:
                repositories.update_grouping_batch(Mock(), 7, {"result_payload": batch["result_payload"]})
            self.assertEqual(refresh.call_count, 1 if status == "success" else 0)

    def test_no_person_verdict_triggers_refresh_without_waiting_for_next_grouping(self):
        with patch.object(summary, "refresh_for_triggers") as refresh:
            repositories.set_trigger_motion_person_present(Mock(), 4, present=False, confidence=.9)
        self.assertEqual(refresh.call_args.args[1], {4})

    def test_only_closed_successful_memberships_can_resolve_unknown(self):
        db = Mock()
        with patch.object(repositories, "_fetch_all_dicts", return_value=[{"trigger_id": 4}]):
            self.assertEqual(repositories.list_completed_grouping_trigger_ids(db, [4]), {4})
        sql = str(db.execute.call_args.args[0])
        self.assertIn("b.status = 'success'", sql)
        self.assertIn("gi.status = 'grouped'", sql)
        self.assertIn("other.role <> gi.role", sql)
