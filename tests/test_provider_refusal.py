import json
import unittest
from unittest.mock import Mock, patch

from app.services import workflow_service as workflow


class ProviderRefusalTests(unittest.TestCase):
    def test_plain_rejection_is_not_a_json_error_or_a_grouping_result(self):
        text = "The request was rejected because it was considered high risk"
        with self.assertRaisesRegex(workflow.ProviderRefusalError, "automatic retries stopped"):
            workflow._extract_json_object(text)
        with self.assertRaises(ValueError):
            workflow._extract_json_object("unrelated malformed output")
        self.assertEqual(workflow._extract_json_object(json.dumps({"notes": [text]})), {"notes": [text]})

    def test_openrouter_rejections_retain_usage_and_raw_response(self):
        for message, finish in [
            ({"content": "The request was rejected because it was considered high risk"}, "stop"),
            ({"content": "", "refusal": "Policy rejection"}, "stop"),
            ({"content": ""}, "content_filter"),
        ]:
            raw = {"choices": [{"message": message, "finish_reason": finish}], "usage": {"cost": 0.002}}
            response = Mock()
            response.__enter__ = Mock(return_value=response)
            response.__exit__ = Mock(return_value=False)
            response.read.return_value = json.dumps(raw).encode()
            with self.subTest(message=message), patch.object(workflow.settings, "openrouter_api_key", "test"), \
                 patch.object(workflow, "urlopen", return_value=response):
                with self.assertRaises(workflow.ProviderRefusalError) as caught:
                    workflow._call_openrouter_vision_summary(prompt="test", image_urls=[], model_name="test", allow_text_only=True)
            self.assertEqual(caught.exception.meta["raw_response"], raw)
            self.assertEqual(caught.exception.meta["usage"]["actual_cost_usd"], 0.002)

    def test_rejection_is_logged_and_billed_once_without_retries(self):
        refusal = workflow.ProviderRefusalError("Provider rejected the request")
        refusal.meta = {"raw_response": {"id": "test"}, "raw_usage": {"cost": 0.002}}
        dispatch = Mock(side_effect=refusal)
        db = Mock()
        with patch.object(workflow, "_run_with_hard_deadline", side_effect=lambda fn, **kwargs: fn()), \
             patch.object(workflow.repositories, "append_script_run_call", return_value=0), \
             patch.object(workflow.repositories, "replace_script_run_call") as replace, \
             patch.object(workflow, "_record_grouping_cost") as cost, \
             patch.object(workflow.time, "sleep") as sleep:
            with self.assertRaises(workflow.ProviderRefusalError):
                workflow._call_vision_with_retry(dispatch, description="Grouping direct", prompt="test", image_urls=[], db=db, script_run_id=1)
        dispatch.assert_called_once()
        sleep.assert_not_called()
        cost.assert_called_once_with(db, 1, refusal.meta)
        self.assertEqual(replace.call_args.args[3]["outcome"], "provider_refusal")
        self.assertEqual(replace.call_args.args[3]["response"]["raw_usage"], {"cost": 0.002})
