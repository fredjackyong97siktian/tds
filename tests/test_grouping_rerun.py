from contextlib import ExitStack
from datetime import datetime, timedelta
import copy
import unittest
from unittest.mock import Mock, patch

from app.services import grouping_rerun as rerun, grouping_expand, grouping_estimate
from app.services import workflow_service as workflow
from app.services import grouping_matching_settings


class GroupingRerunTests(unittest.TestCase):
    def setUp(self):
        expand_patcher = patch.object(grouping_matching_settings, "EXPAND_ENABLED", True)
        expand_patcher.start()
        self.addCleanup(expand_patcher.stop)
        patcher = patch.object(grouping_matching_settings, "load", return_value=grouping_matching_settings.MatchingSettings(architecture="legacy"))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.group = {"group_id": 1, "entry": [1], "exit": [2], "source": "jev_grouping_adjacent"}
        self.checkpoint = {"version": 1, "input_trigger_ids": [1, 2, 3], "groups": [self.group],
                           "remaining_trigger_ids": [3], "adjacent_script_run_id": 5}
        self.batch = {"id": 7, "location_id": 2, "status": "success", "result_payload": {
            "stage_checkpoints": {"adjacent": self.checkpoint, "direct": self.checkpoint}}}
        self.items = [{"trigger_id": value} for value in [1, 2, 3]]

    def prepare(self, stage, batch=None):
        with patch.object(rerun.repositories, "list_grouping_items", return_value=self.items):
            return rerun.prepare(Mock(), batch or self.batch, stage)

    def test_order_and_only_prior_checkpoints_survive(self):
        for stage, kept, seed in [("adjacent", [], None), ("direct", ["adjacent"], self.checkpoint),
                                  ("expand", ["adjacent", "direct"], self.checkpoint)]:
            with self.subTest(stage=stage):
                plan = self.prepare(stage)
                self.assertEqual(list(plan["stage_checkpoints"]), kept)
                self.assertEqual(plan["rerun_seed"], seed)
                self.assertEqual(plan["rerun_start_stage"], stage)
                self.assertFalse(plan["resume_allowed"])

    def test_checkpoint_is_detached_and_input_changes_are_rejected(self):
        plan = self.prepare("direct")
        plan["rerun_seed"]["groups"].clear()
        self.assertEqual(self.checkpoint["groups"], [self.group])
        self.items.append({"trigger_id": 4})
        with self.assertRaisesRegex(ValueError, "trigger set has changed"):
            self.prepare("direct")

    def test_missing_checkpoint_cannot_silently_rerun_or_skip_earlier_stages(self):
        batch = {**self.batch, "status": "failed", "result_payload": {}}
        with patch.object(rerun.repositories, "get_latest_successful_grouping_stage_script_run", return_value=None):
            with self.assertRaisesRegex(ValueError, "unavailable"):
                self.prepare("direct", batch)
            with self.assertRaisesRegex(ValueError, "unavailable"):
                self.prepare("expand", batch)
        with self.assertRaises(ValueError):
            self.prepare("invalid")

    def test_legacy_expand_keeps_adjacent_and_direct_but_drops_expand_groups(self):
        expanded = {"entry": [3], "exit": [2], "source": "jev_grouping_expand"}
        batch = {**self.batch, "result_payload": {"groups": [self.group, expanded]}}
        self.assertEqual(self.prepare("expand", batch)["rerun_seed"]["groups"], [self.group])

    def test_legacy_adjacent_log_can_seed_direct(self):
        import json
        prior = {"id": 9, "stdout_log": json.dumps({"input_trigger_ids": [1, 2, 3],
            "matched_groups": [self.group], "remaining_trigger_ids": [3]})}
        with patch.object(rerun.repositories, "get_latest_successful_grouping_stage_script_run", return_value=prior):
            seed = self.prepare("direct", {**self.batch, "result_payload": {}})["rerun_seed"]
        self.assertEqual(seed["adjacent_script_run_id"], 9)

    def test_execution_runs_only_selected_stage_and_downstream_and_keeps_groups(self):
        for stage in ["adjacent", "direct", "expand"]:
            with self.subTest(stage=stage), ExitStack() as stack:
                plan = self.prepare(stage)
                batch = {**self.batch, "result_payload": plan, "window_start": datetime(2026, 10, 26, 10),
                         "window_end": datetime(2026, 10, 26, 11), "period_code": "manual"}
                frame = {"index": 1, "image_url": "https://example.test/frame.jpg", "status": "ok"}
                items = [{"trigger_id": value, "frame_payload": {"frames": [frame]}} for value in [1, 2, 3]]
                stack.enter_context(patch.object(workflow.repositories, "get_grouping_batch", return_value=batch))
                stack.enter_context(patch.object(workflow.repositories, "list_grouping_items", return_value=items))
                stack.enter_context(patch.object(workflow.repositories, "get_trigger", side_effect=lambda db, value: {
                    "trigger_time": batch["window_start"] + timedelta(minutes=value), "phone_entry_id": value if value in [1, 3] else None}))
                for name in ["_refresh_grouping_item_frame_payloads", "_record_grouping_cost", "_persist_trigger_appearances"]:
                    stack.enter_context(patch.object(workflow, name))
                for name, value in [("_grouping_model_name_label", "test_grouping_direct"),
                                    ("_grouping_stage_label", "test_grouping_summary"),
                                    ("_current_grouping_model_name", "test"), ("_current_grouping_provider_tag", "test")]:
                    stack.enter_context(patch.object(workflow, name, return_value=value))
                stack.enter_context(patch.object(workflow.settings, "grouping_text_enabled", False))
                stack.enter_context(patch.object(workflow.settings, "grouping_direct_enabled", False))
                stack.enter_context(patch.object(workflow, "_grouping_frames_per_trigger", return_value=5))
                stack.enter_context(patch.object(workflow.time, "sleep"))
                stack.enter_context(patch.object(workflow.repositories, "update_grouping_batch"))
                stack.enter_context(patch.object(workflow.repositories, "create_script_run_started", return_value=20))
                stack.enter_context(patch.object(workflow.repositories, "list_confirmed_non_customer_trigger_ids", return_value=set()))
                adjacent = stack.enter_context(patch.object(workflow, "_run_grouping_adjacent_pass", return_value=(
                    [{"trigger_id": 3, "phone_entry_id": 3, "trigger_time": batch["window_start"] + timedelta(minutes=3), "frames": [frame]}],
                    [copy.deepcopy(self.group)], [], [], {}, {}, 5)))
                direct = stack.enter_context(patch.object(workflow, "_call_grouping_vision", return_value=(
                    {"groups": [], "open_entries": [3], "unknown": [], "notes": []}, {})))
                expanded = {"group_id": 2, "entry": [3], "exit": [2], "source": "jev_grouping_expand"}
                expand = stack.enter_context(patch.object(grouping_expand, "run", return_value=([expanded], {}, [])))
                result, _, _ = workflow._run_gemini_grouping_for_batch(Mock(), batch_id=7)
                self.assertEqual(adjacent.call_count, int(stage == "adjacent"))
                self.assertEqual(direct.call_count, int(stage != "expand"))
                expand.assert_called_once()
                self.assertEqual(result["groups"], [self.group, expanded])
                self.assertEqual(result["stage_checkpoints"]["direct"]["groups"], [self.group])
                self.assertEqual(len(expand.call_args.kwargs["triggers"]), 3)

    def test_expand_estimate_does_not_count_skipped_model_calls(self):
        with patch.object(grouping_estimate, "_timing", return_value={"sample_runs": 0, "seconds_per_unit": None}):
            result = grouping_estimate.estimate_inputs(Mock(), [[{"trigger_id": 1, "frames": [{}]}]], start_stage="expand", force_direct=True)
        self.assertEqual(result["adjacent_checks"], 0)
        self.assertEqual(result["direct_chunks_estimate"], 0)
