import unittest
from unittest.mock import Mock, patch

from app import repositories
from app.routers import filtering


class ReceiptOwnerItemTests(unittest.TestCase):
    def test_legacy_detail_loads_exact_receipts_for_its_location(self):
        result = {"id": 1, "location_id": 2, "factor_payload": {"transaction_assignment": {
            "decisions": [{"receipt_number": "abc", "status": "uncertain"}]}}}
        row = {"receipt_number": "abc", "total_amount": 1089, "details": [
            {"item_name": "Drink", "quantity": 2, "subtotal": 1089}]}
        with patch.object(repositories, "get_filter_confidence_result_detail", return_value=result), \
             patch.object(repositories, "list_paid_transactions_by_receipts", return_value=[row]) as lookup:
            returned = filtering.get_confidence_result(1, db=Mock())
        self.assertEqual(lookup.call_args.kwargs, {"location_id": 2, "receipts": ["abc"]})
        decision = returned["factor_payload"]["transaction_assignment"]["decisions"][0]
        self.assertEqual(decision["receipt_transaction"]["details"][0]["quantity"], 2)
        self.assertEqual(decision["status"], "uncertain")

    def test_saved_items_do_not_query_live_receipts(self):
        result = {"factor_payload": {"transaction_assignment": {"decisions": [
            {"receipt_number": "abc", "receipt_transaction": {"details": []}}]}}}
        with patch.object(repositories, "get_filter_confidence_result_detail", return_value=result), \
             patch.object(repositories, "list_paid_transactions_by_receipts") as lookup:
            filtering.get_confidence_result(1, db=Mock())
        lookup.assert_not_called()

    def test_receipt_lookup_is_bound_and_scoped(self):
        db = Mock()
        db.execute.return_value.mappings.return_value.all.return_value = []
        repositories.list_paid_transactions_by_receipts(db, location_id=2, receipts=["abc'_%"])
        sql, params = db.execute.call_args.args
        self.assertNotIn("abc'_%", str(sql))
        self.assertIn("=:location_id", str(sql))
        self.assertIn("=:paid", str(sql))
        self.assertEqual(params["receipt_0"], "abc'_%")
