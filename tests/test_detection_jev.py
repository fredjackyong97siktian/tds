from contextlib import nullcontext
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import io
import json
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from app.routers import sessions
from app.services import detection_analysis, detection_jev


def answer(decision="reasonable"):
    probabilities = {key: 0.3 for key in ("reasonable", "suspicious", "insufficient_evidence")}
    probabilities[decision] = 0.4
    basis = {key: 0.0 for key in detection_jev.QUESTIONS["evidence_basis"]["criteria"]}
    basis["unclear"] = 1.0
    return {"model": "typesafe/jev-1.16.0", "answers": {
        "detection_status": {"type": "choice", "choice": decision, "confidence": 0.01, "probabilities": probabilities},
        "evidence_basis": {"type": "choice", "choice": "unclear", "confidence": 1.0, "probabilities": basis},
    }, "usage": {"input_tokens": 104131, "output_tokens": 134, "cost": 0.004373502}}


class DetectionJevTests(unittest.TestCase):
    def setUp(self):
        self.frames = [{"role": "entry" if i < 6 else "exit" if i >= 34 else "kiosk",
                        "image_url": f"data:image/jpeg;base64,fixture{i}", "sample_time": "2027-01-02 10:00:00"} for i in range(40)]

    def test_request_uses_all_original_frames_and_only_relevant_transaction_fields(self):
        context = {"session_id": 7, "customer_phone": "must-not-send", "previous_verdict": "must-not-send",
                   "transactions": [{"status": "paid", "total_items": 3, "total_amount": 10.5, "receipt_number": "must-not-send",
                                     "details": [{"item_name": "Chips", "quantity": 3, "subtotal": 10.5}]}]}
        source = deepcopy(context)
        body = detection_jev.build_request(context, self.frames, "typesafe/jev-1.16")
        self.assertEqual(body["model"], "typesafe/jev-1.16")
        self.assertEqual(len(body["state"]["frames"]), 40)
        self.assertEqual([item["image"]["image_url"]["url"] for item in body["state"]["frames"]], [f["image_url"] for f in self.frames])
        self.assertEqual(body["state"]["context"]["transactions"][0]["total_amount"], 10.5)
        self.assertNotIn("must-not-send", json.dumps(body))
        self.assertNotIn("min_confidence", json.dumps(body))
        self.assertEqual(context, source)

    def test_native_timestamps_dates_and_decimals_are_json_safe_without_timezone_changes(self):
        local = datetime(2027, 1, 2, 10, 30, tzinfo=timezone(timedelta(hours=8)))
        utc = datetime(2027, 1, 2, 2, 30, tzinfo=timezone.utc)
        naive = datetime(2027, 1, 2, 10, 30)
        frames = [{**self.frames[0], "sample_time": naive}, {**self.frames[6], "playback_offset_seconds": Decimal("1.25")}]
        context = {"transactions": [{"status": "paid", "transaction_time": local, "initiated_at": utc,
                                     "payment_attempt_at": date(2027, 1, 2), "total_amount": Decimal("10.50"), "total_items": Decimal("3"),
                                     "details": [{"item_name": "Chips", "quantity": Decimal("3"), "price": Decimal("3.50")}]}],
                   "kiosk_videos": [{"captured_start_time": naive, "captured_end_time": local, "playback_duration_seconds": Decimal("52.24")}]}
        body = json.loads(json.dumps(detection_jev.build_request(context, frames, "typesafe/jev-1.16"), allow_nan=False))
        transaction = body["state"]["context"]["transactions"][0]
        self.assertEqual(transaction["transaction_time"], "2027-01-02T10:30:00+08:00")
        self.assertEqual(transaction["initiated_at"], "2027-01-02T02:30:00+00:00")
        self.assertEqual(transaction["payment_attempt_at"], "2027-01-02")
        self.assertEqual(transaction["total_amount"], 10.5)
        self.assertEqual(transaction["total_items"], 3)
        self.assertEqual(transaction["details"][0]["price"], 3.5)
        self.assertEqual(body["state"]["frames"][0]["sample_time"], "2027-01-02T10:30:00")
        self.assertEqual(body["state"]["frames"][1]["playback_offset_seconds"], 1.25)
        self.assertEqual(context["transactions"][0]["transaction_time"], local)

    def test_transport_sends_native_camera_timestamps_as_json_strings(self):
        raw = answer()
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=None)
        response.read.return_value = json.dumps(raw).encode()
        camera_time = datetime(2027, 1, 2, 10)
        context = {"kiosk_videos": [{"captured_start_time": camera_time, "captured_end_time": camera_time + timedelta(minutes=2)}]}
        with patch.object(detection_jev.settings, "openrouter_api_key", "fixture-key"), \
             patch.object(detection_jev, "urlopen", return_value=response) as request:
            detection_jev.call_jev(context, self.frames, model_name="typesafe/jev-1.16")
        sent = json.loads(request.call_args.args[0].data)
        self.assertEqual(sent["state"]["context"]["kiosk_videos"][0]["captured_start_time"], "2027-01-02T10:00:00")
        request.assert_called_once()

    def test_invalid_evidence_never_calls_provider(self):
        for frames in ([], self.frames * 2, [{"role": "entry", "image_url": "https://external/image"}],
                       [{"role": "kiosk", "image_url": "https://external/image"}]):
            with self.subTest(frames=len(frames)), self.assertRaises(ValueError):
                detection_jev.build_request({}, frames, "typesafe/jev-1.16")

    def test_openrouter_transport_calls_decisions_once_and_preserves_raw_usage_before_validation(self):
        response = Mock()
        raw = answer()
        raw["answers"] = {}  # Even a malformed billed answer must retain usage.
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=None)
        response.read.return_value = json.dumps(raw).encode()
        captured = []
        with patch.object(detection_jev.settings, "openrouter_api_key", "fixture-openrouter-key"), \
             patch.object(detection_jev.settings, "openrouter_base_url", "https://openrouter.test/api/v1"), \
             patch.object(detection_jev, "urlopen", return_value=response) as request:
            actual = detection_jev.call_jev({}, self.frames, model_name="typesafe/jev-1.16", on_response=captured.append)
        self.assertEqual(actual, raw)
        self.assertEqual(captured, [raw])
        self.assertEqual(request.call_count, 1)
        self.assertEqual(request.call_args.args[0].full_url, "https://openrouter.test/api/v1/decisions")
        sent = json.loads(request.call_args.args[0].data)
        self.assertNotIn("messages", sent)
        self.assertNotIn("stream", sent)
        self.assertEqual(sent["model"], "typesafe/jev-1.16")

    def test_expired_key_error_is_visible_and_never_retried(self):
        error = HTTPError("https://api.test", 401, "Unauthorized", {}, io.BytesIO(b'{"error":"API key expired: fixture-secret"}'))
        with patch.object(detection_jev.settings, "openrouter_api_key", "fixture-secret"), \
             patch.object(detection_jev, "urlopen", side_effect=error) as request:
            with self.assertRaisesRegex(RuntimeError, "HTTP 401.*API key expired") as caught:
                detection_jev.call_jev({}, self.frames, model_name="typesafe/jev-1.16")
        request.assert_called_once()
        self.assertNotIn("fixture-secret", str(caught.exception))

    def test_transport_failure_does_not_retry(self):
        with patch.object(detection_jev.settings, "openrouter_api_key", "fixture-key"), \
             patch.object(detection_jev, "urlopen", side_effect=URLError("offline")) as request:
            with self.assertRaisesRegex(RuntimeError, "No automatic paid retry"):
                detection_jev.call_jev({}, self.frames, model_name="typesafe/jev-1.16")
        request.assert_called_once()

    def test_low_confidence_choice_is_used_without_override(self):
        for decision, session_status in detection_analysis.DECISIONS.items():
            with self.subTest(decision=decision), patch.object(detection_analysis, "save") as save:
                result = detection_analysis._apply(Mock(), 7, {"script_run_id": 11}, answer(decision))
            self.assertEqual(result["decision"], decision)
            self.assertEqual(result["confidence"], 0.01)
            self.assertEqual(result["cost_amount"], 0.004373502)
            self.assertEqual(result["model"], "typesafe/jev-1.16.0")
            self.assertEqual(save.call_args.kwargs["session_status"], session_status)

    def test_explicit_new_attempt_can_retry_resolved_and_cancelled_results(self):
        for status in ("success", "failed", "cancelled"):
            previous = {"status": status, "decision": "reasonable", "script_run_id": 9, "cost_amount": 0.005, "message": "Old message"}
            with patch.object(detection_analysis, "session_lock", return_value=nullcontext(True)), \
                 patch.object(detection_analysis.repositories, "get_session", return_value={"result_summary": {"detection_analysis": previous}}), \
                 patch.object(detection_analysis, "current_model", return_value="typesafe/jev-1.16"), \
                 patch.object(detection_analysis, "save"):
                queued = detection_analysis.retry(Mock(), 7, new_attempt=True)
            self.assertEqual(queued["status"], "queued")
            self.assertEqual(queued["model"], "typesafe/jev-1.16")
            self.assertEqual(queued["script_run_id"], 9)
            self.assertTrue(queued["new_attempt_requested"])
            self.assertNotIn("message", queued)
            self.assertEqual(previous["status"], status)

    def test_retry_endpoint_only_queues_and_reports_paused_worker(self):
        with patch.object(detection_analysis, "retry", return_value={"status": "queued"}) as retry, \
             patch.object(sessions.repositories, "is_worker_paused", return_value=True):
            response = sessions.retry_detection_analysis(7, db=Mock(), payload=sessions.DetectionRetryRequest(new_attempt=True))
        self.assertTrue(response["worker_paused"])
        self.assertTrue(retry.call_args.kwargs["new_attempt"])
