import base64
from datetime import datetime
from unittest import TestCase
from unittest.mock import Mock, patch

from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from fastapi import HTTPException

from app.routers.theft_actions import ManualPaymentRequest, record_payment
from app.services import payment_proofs as proofs, theft_receipts


class PaymentProofTests(TestCase):
    def test_manual_stripe_uses_uploaded_proof_and_requires_payment_intent(self):
        db = Mock()
        payload = ManualPaymentRequest(payment_method="stripe", payment_sen=250, reference="cus_test",
                                       paid_at="2025-01-01T00:00:00Z", proof="test", saved_at="now",
                                       expected_total=750, expected_paid=500, triggered_by="staff")
        with patch.object(theft_receipts, "require_saved", return_value=({}, 250)), \
             patch.object(proofs, "bank_pdf", return_value=b"uploaded"), \
             patch.object(proofs, "record", return_value=(9, None)) as record, \
             patch.object(proofs, "get_payment", return_value={"id": 9}), \
             patch.object(proofs, "store_pdf") as store:
            with self.assertRaises(HTTPException) as error:
                record_payment(1, payload, db)
            self.assertEqual(error.exception.status_code, 400)
            record.assert_not_called()
            payload.reference = "pi_test"
            self.assertEqual(record_payment(1, payload, db)["payment_id"], 9)
            self.assertEqual(record.call_args.args[4:], (250, "stripe", "pi_test", "staff"))
            store.assert_called_once_with(db, {"id": 9}, b"uploaded")
            db.commit.assert_called_once()

    def test_full_settlement_sets_theft_status(self):
        with create_engine("sqlite://").connect() as db:
            db.exec_driver_sql("attach database ':memory:' as sesamedb")
            db.exec_driver_sql("create table sesamedb.`transaction` (receiptNumber text, total integer, status text)")
            db.exec_driver_sql("insert into sesamedb.`transaction` values ('TFT1', 750, 'theft_pending')")
            theft_receipts.mark_paid(db, "TFT1", 750)
            self.assertEqual(db.exec_driver_sql("select status from sesamedb.`transaction`").scalar(), "theft")

    def test_mixed_payments_numbering_and_final_settlement(self):
        sheet = {"receipt_number": "TFT001223212321", "total_sen": 750, "line_items": [{"quantity": 1}]}
        with create_engine("sqlite://").connect() as db, \
             patch.object(theft_receipts, "mark_paid") as paid, \
             patch.object(proofs.repositories, "create_transaction") as transaction:
            db.exec_driver_sql("""create table tds_theft_payment_receipt (
                id integer primary key, session_id integer, receipt_number text, theft_action_id integer,
                payment_method text, payment_reference text, stripe_charge_id text, receipt_url text,
                amount_sen integer, paid_at_utc datetime, recorded_by text, unique(payment_method,payment_reference))""")
            proofs.record(db, 1, sheet, 750, 500, "bank_transfer", "ref", "staff")
            paid.assert_not_called()
            transaction.assert_not_called()
            with self.assertRaises(IntegrityError):
                proofs.record(db, 1, sheet, 250, 100, "bank_transfer", "ref", "staff")
            with self.assertRaises(ValueError):
                proofs.record(db, 1, sheet, 250, 251, "stripe", "pi_test", "staff")
            proofs.record(db, 1, sheet, 250, 250, "stripe", "pi_test", "staff")
            paid.assert_called_once_with(db, sheet["receipt_number"], 750)
            self.assertEqual(transaction.call_args.args[2]["total_amount"], 750)
            rows = theft_receipts.payments(db, 1, sheet["receipt_number"])
            self.assertEqual([proofs.object_key(row) for row in rows],
                             ["theft_receipt/TFT001223212321-1.pdf", "theft_receipt/TFT001223212321-2.pdf"])
            with self.assertRaises(ValueError):
                theft_receipts.payments(db, 2, sheet["receipt_number"])

    def test_private_pdf_and_permanent_url(self):
        row = dict(id=3, receipt_number="TFT123", sequence=2, amount_sen=750, paid_at_utc=datetime.now(),
                   payment_reference="pi_test", stripe_charge_id="ch_test")
        data = proofs.stripe_pdf(row)
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertEqual(proofs.bank_pdf(base64.b64encode(data)), data)
        with self.assertRaises(ValueError):
            proofs.bank_pdf(base64.b64encode(b"not a receipt"))
        db = Mock()
        with patch.object(proofs.spaces, "_spaces_client") as client, \
             patch.object(proofs.spaces, "generate_public_object_url", return_value="https://cdn.example/theft_receipt/TFT123-2.pdf"):
            proofs.store_pdf(db, row, data)
            self.assertEqual(client.return_value.put_object.call_args.kwargs["ACL"], "private")
            self.assertEqual(db.execute.call_args.args[1], {"id": 3, "url": "https://cdn.example/theft_receipt/TFT123-2.pdf"})
