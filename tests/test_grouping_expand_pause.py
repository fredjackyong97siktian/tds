import unittest
from unittest.mock import Mock, patch

from app.services import grouping_estimate, grouping_matching_settings as config, grouping_rerun


class ExpandPauseTests(unittest.TestCase):
    def test_current_default_pipeline_is_adjacent_only(self):
        self.assertFalse(config.EXPAND_ENABLED)
        self.assertEqual(config.active_stages(), ("adjacent",))

    def test_expand_reruns_rejected_for_both_architectures(self):
        for architecture in ("sliding", "legacy"):
            with self.assertRaisesRegex(ValueError, "Expand is temporarily disabled"):
                grouping_rerun.prepare(Mock(), {"id": 1}, "expand", architecture=architecture)
            with patch.object(config, "load", return_value=config.MatchingSettings(architecture=architecture)):
                with self.assertRaisesRegex(ValueError, "Expand is temporarily disabled"):
                    grouping_estimate.preview_grouping(Mock(), mode="retry", batch_id=1, start_stage="expand")

    def test_no_expand_option_or_estimated_requests_when_paused(self):
        with patch.object(config, "load", return_value=config.MatchingSettings()), \
             patch.object(grouping_rerun.repositories, "list_grouping_items", return_value=[]):
            options = grouping_rerun.options(Mock(), {"id": 1}, architecture="sliding")
            estimate = grouping_estimate.estimate_inputs(Mock(), [])
        self.assertEqual([item["stage"] for item in options], ["adjacent"])
        self.assertEqual(options[0]["stages"], ["adjacent"])
        self.assertFalse(estimate["expand_enabled"])
        self.assertEqual(estimate["expand_requests_estimate"], 0)
