import json
from datetime import datetime
import unittest
from unittest.mock import Mock, patch
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

from pydantic import ValidationError

from app import repositories
from app.routers.theft_actions import TheftActionLineItem, TheftWorksheetRequest, save_worksheet, search_products
from app.services import workflow_service as workflow
from app.services import theft_receipts


class TheftWorksheetTests(unittest.TestCase):
    def test_linked_access_in_both_directions_and_duplicate_links(self):
        with create_engine("sqlite://").connect() as db:
            db.exec_driver_sql("create table fingerprint (id integer, fingerprint text, status text)")
            db.exec_driver_sql("create table phonenumber (id integer, participantId text, status text)")
            db.exec_driver_sql("create table entrylink (fingerprintId integer, phonenumberId integer)")
            db.exec_driver_sql("insert into fingerprint values (42, 'card', 'DEMANDING')")
            db.exec_driver_sql("insert into phonenumber values (7, '60123', 'ACCESS'), (8, '60456', 'BLOCKED')")
            db.exec_driver_sql("insert into entrylink values (42,7),(42,7),(42,8)")
            phones = repositories.linked_entry_access(db, {"method": "entrylogs", "entry_id": "42"})
            self.assertEqual([p["display_value"] for p in phones], ["60123", "60456"])
            self.assertEqual(phones[1]["status"], "BLOCKED")
            self.assertEqual(repositories.linked_entry_access(db, phones[0]), [
                {"method": "entrylogs", "entry_id": "42", "display_value": "card", "status": "DEMANDING"}])
            self.assertEqual(repositories.linked_entry_access(db, {"method": "entrylogs", "entry_id": "99"}), [])

    def test_card_recipient_must_still_be_linked(self):
        db = Mock()
        card = {"entry_id": "42", "method": "entrylogs"}
        with patch.object(workflow, "get_theft_action_access", return_value=card), \
             patch.object(repositories, "linked_entry_access", return_value=[
                 {"display_value": "60123"}, {"display_value": "60456"}]) as lookup:
            self.assertIsNone(workflow.resolve_theft_action_fallback_phone(db, 10))
            self.assertEqual(workflow.resolve_theft_action_fallback_phone(db, 10, "60456"), "60456")
            lookup.assert_called_with(db, card)
            lookup.return_value = [{"display_value": "60123"}]
            with self.assertRaisesRegex(ValueError, "not linked"):
                workflow.resolve_theft_action_fallback_phone(db, 10, "60456")

    def test_phone_identity_resolves_qrentry_not_phone_access_row(self):
        db = Mock()
        db.execute.return_value.mappings.return_value.first.return_value = {
            "id": 456, "participantId": "60123456789"}
        with patch.object(repositories, "_whitelist_source_config") as access_config:
            identity = repositories.get_phone_entry_identity(db, 456)
        sql, params = db.execute.call_args.args
        self.assertIn("from qrentry", str(sql))
        self.assertNotIn("from phonenumber", str(sql))
        self.assertEqual(params["entry_id"], "456")
        self.assertEqual(identity["phone_number"], "60123456789")
        access_config.assert_not_called()

    def test_phone_access_matches_number_and_returns_phone_access_row_id(self):
        db = Mock()
        db.execute.return_value.mappings.return_value.all.return_value = [
            {"entry_id": "7", "display_value": "60123456789", "status": "BLOCKED"}]
        result = repositories.get_phone_access_status(db, "+60123456789")
        sql, params = db.execute.call_args.args
        self.assertIn("from phonenumber", str(sql))
        self.assertIn("participantId", str(sql))
        self.assertEqual(params, {"phone_number": "60123456789"})
        self.assertEqual(result["entry_id"], "7")
        self.assertEqual(result["method"], "qrentry")
        db.commit.assert_not_called()

    def test_phone_session_uses_qr_identity_and_not_the_entry_record_id_for_updates(self):
        with patch.object(workflow, "_get_session_entry_identity", return_value=("phone", 456)), \
             patch.object(repositories, "get_phone_entry_identity", return_value={"phone_number": "60123456789"}), \
             patch.object(repositories, "get_phone_access_status", return_value={"entry_id": "7", "method": "qrentry", "status": "ACCESS"}) as access:
            result = workflow.get_theft_action_access(Mock(), 2115)
        self.assertEqual(access.call_args.args[1], "60123456789")
        self.assertEqual(result["entry_id"], "7")

    def test_phone_demand_is_rejected_on_server_without_database_write(self):
        db = Mock()
        with self.assertRaisesRegex(ValueError, "ACCESS, BLOCKED"):
            repositories.update_entry_status(db, method="qrentry", entry_id="7", status_value="DEMANDING")
        db.execute.assert_not_called()

    def test_duplicate_phone_access_records_disable_actions(self):
        db = Mock()
        db.execute.return_value.mappings.return_value.all.return_value = [{"entry_id": "7"}, {"entry_id": "8"}]
        with self.assertRaisesRegex(ValueError, "Multiple access-control records"):
            repositories.get_phone_access_status(db, "60123456789")

    def test_access_status_matches_fingerprint_value_and_returns_access_row_id(self):
        db = Mock()
        db.execute.return_value.mappings.return_value.all.return_value = [
            {"entry_id": "7", "display_value": "example-fingerprint", "status": "BLOCKED"}]
        result = repositories.get_card_access_status(db, "example-fingerprint")
        sql, params = db.execute.call_args.args
        self.assertIn("from fingerprint", str(sql))
        self.assertIn("cast(fingerprint as binary)", str(sql))
        self.assertEqual(params, {"fingerprint": "example-fingerprint"})
        self.assertEqual(result["entry_id"], "7")
        self.assertEqual(result["method"], "entrylogs")
        db.commit.assert_not_called()

    def test_duplicate_fingerprints_disable_actions_instead_of_picking_a_row(self):
        db = Mock()
        db.execute.return_value.mappings.return_value.all.return_value = [{"entry_id": "7"}, {"entry_id": "8"}]
        with self.assertRaisesRegex(ValueError, "Multiple access-control records"):
            repositories.get_card_access_status(db, "example-fingerprint")

    def test_session_access_uses_entrylog_identity_but_access_control_id(self):
        with patch.object(workflow, "_get_session_entry_identity", return_value=("credit_card", 456)), \
             patch.object(repositories, "get_credit_card_entry_identity", return_value={"fingerprint": "example-fingerprint"}) as entry, \
             patch.object(repositories, "get_card_access_status", return_value={"entry_id": "7", "status": "ACCESS"}) as access:
            result = workflow.get_theft_action_access(Mock(), 2115)
        self.assertEqual(entry.call_args.args[1], 456)
        self.assertEqual(access.call_args.args[1], "example-fingerprint")
        self.assertEqual(result["entry_id"], "7")

    def test_missing_access_record_is_not_created_and_has_no_action_id(self):
        with patch.object(workflow, "_get_session_entry_identity", return_value=("credit_card", 456)), \
             patch.object(repositories, "get_credit_card_entry_identity", return_value={"fingerprint": "example-fingerprint"}), \
             patch.object(repositories, "get_card_access_status", return_value=None):
            result = workflow.get_theft_action_access(Mock(), 2115)
        self.assertIsNone(result["entry_id"])
        self.assertIsNone(result["status"])
        self.assertIn("No fingerprint access-control record", result["message"])

    def test_card_identity_resolves_entrylog_not_access_control_row(self):
        db = Mock()
        db.execute.return_value.mappings.return_value.first.return_value = {
            "id": 456, "fingerprint": "example-fingerprint", "paymentMethodId": "pm_example",
            "customerStripeId": "cus_example", "last4": "1234"}
        with patch.object(repositories, "_whitelist_source_config") as access_config:
            identity = repositories.get_credit_card_entry_identity(db, 456)
        sql, params = db.execute.call_args.args
        self.assertIn("from entrylogs", str(sql))
        self.assertNotIn("from fingerprint", str(sql))
        self.assertEqual(params["entry_id"], "456")
        self.assertEqual(identity["fingerprint"], "example-fingerprint")
        self.assertEqual(identity["payment_method_id"], "pm_example")
        self.assertEqual(identity["customer_stripe_id"], "cus_example")
        access_config.assert_not_called()

    def test_missing_fingerprint_is_never_replaced_by_numeric_entry_id(self):
        db = Mock()
        db.execute.return_value.mappings.return_value.first.return_value = {"id": 456, "fingerprint": None}
        self.assertIsNone(repositories.get_credit_card_entry_identity(db, 456)["fingerprint"])
        with patch.object(repositories, "get_credit_card_entry_identity", return_value=None):
            self.assertEqual(repositories._resolve_trigger_entry_identity(db,
                phone_entry_id=None, credit_card_entry_id=456), ("Fingerprint", None))

    def test_paid_sen_becomes_ringgit_and_saved_items_are_loaded(self):
        saved = {"line_items": [{"name": "Bottle", "barcode": "123", "price": 2.5, "quantity": 1}]}
        with patch.object(workflow, "_get_session_entry_identity", return_value=("credit_card", 12)), \
             patch.object(repositories, "get_credit_card_entry_identity", return_value={"fingerprint": "test-fingerprint", "customer_stripe_id": "cus_example"}), \
             patch.object(repositories, "get_session", return_value={"result_summary": {"theft_worksheet": saved}}), \
             patch.object(repositories, "list_theft_actions_for_session", return_value=[]), \
             patch.object(repositories, "has_successful_theft_action", return_value=False), \
             patch.object(repositories, "get_transaction_total_amount", return_value=750):
            result = workflow.get_theft_action_worksheet(Mock(), 2115)
        self.assertEqual(result["paid_total_amount"], 7.5)
        self.assertEqual(result["identity"]["fingerprint"], "test-fingerprint")
        self.assertEqual(result["identity"]["stripe_customer_id"], "cus_example")
        self.assertEqual(result["saved_worksheet"], saved)

    def test_save_persists_without_stripe_or_whatsapp(self):
        payload = TheftWorksheetRequest(line_items=[{"name": "Bottle", "barcode": "0123", "price": 7.5, "quantity": 2}])
        with patch.object(repositories, "lock_theft_receipt_session", return_value=self.visit()), \
             patch.object(repositories, "save_theft_worksheet") as save, \
             patch.object(workflow, "trigger_theft_action_whatsapp") as whatsapp:
            db = Mock()
            db.execute.return_value.first.return_value = None
            db.execute.return_value.lastrowid = 7
            result = save_worksheet(2115, payload, db)
        self.assertEqual(result["status"], "saved")
        self.assertFalse(result["charged"])
        self.assertEqual(save.call_args.args[2]["line_items"][0]["price"], 7.5)
        whatsapp.assert_not_called()

    def visit(self, receipt=None):
        return {"location_id": 2, "location_name": "Edumetro, Subang",
                "trigger_time": datetime(2026, 12, 31, 3, 53, 4), "receipt_number": receipt}

    def test_receipt_and_worksheet_commit_together(self):
        db = Mock()
        db.execute.side_effect = [Mock(**{"first.return_value": None}), Mock(), Mock(lastrowid=7), Mock(lastrowid=8), Mock()]
        payload = TheftWorksheetRequest(line_items=[
            {"name": "Bottle", "barcode": "0123", "price": 16.90, "quantity": 2},
            {"name": "Can", "barcode": "456", "price": 7.50, "quantity": 1}])
        with patch.object(repositories, "lock_theft_receipt_session", return_value=self.visit()):
            result = save_worksheet(2115, payload, db)
        _, header, details, _, worksheet = db.execute.call_args_list
        saved = json.loads(worksheet.args[1]["worksheet"])
        self.assertEqual([line["row_id"] for line in saved["line_items"]], [7, 8])
        self.assertEqual(result["worksheet"], saved)
        self.assertNotIn("status", str(details.args[0]))
        self.assertIn("`text`", str(details.args[0]))
        self.assertIn("theftTime", str(details.args[0]))
        self.assertEqual(header.args[1]["epoch"], "1798660384")
        self.assertIn("theft_pending", str(header.args[0]))
        self.assertEqual(header.args[1]["machine"], "Edumetro")
        self.assertEqual(header.args[1]["before"], 4130)
        self.assertEqual(header.args[1]["total"], 4130)
        self.assertEqual(header.args[1]["entered"], datetime(2026, 12, 30, 19, 53, 4))
        self.assertEqual(result["receipt_number"], "TFT20261231035304")
        self.assertEqual(details.args[1], {"barcode": "0123", "name": "Bottle", "price": 1690, "quantity": 2,
                         "entered": header.args[1]["entered"],
                         "subtotal": 3380, "receipt": result["receipt_number"]})
        self.assertEqual(json.loads(worksheet.args[1]["worksheet"])["receipt_number"], result["receipt_number"])
        db.commit.assert_called_once()

    def test_edit_only_linked_pending_receipt(self):
        for status in ("paid", "theft_pending"):
            db = Mock()
            db.execute.return_value.mappings.return_value.one_or_none.return_value = {"locationId": 2, "status": status}
            db.execute.return_value.scalars.return_value.all.return_value = [7]
            db.execute.return_value.lastrowid = 8
            payload = TheftWorksheetRequest(line_items=[{"row_id": 7, "name": "Can", "barcode": "456", "price": 7.50},
                                                       {"name": "Bottle", "barcode": "789", "price": 2}])
            with patch.object(repositories, "lock_theft_receipt_session", return_value=self.visit("TFT20261231035304")):
                if status == "paid":
                    with self.assertRaises(HTTPException) as error:
                        save_worksheet(2115, payload, db)
                    self.assertEqual(error.exception.status_code, 409)
                    db.commit.assert_not_called()
                    db.rollback.assert_called_once()
                else:
                    result = save_worksheet(2115, payload, db)
                    sql = " ".join(str(call.args[0]).lower() for call in db.execute.call_args_list)
                    self.assertNotIn("delete", sql)
                    self.assertIn("update `sesamedb`.`transactiondetail`", sql)
                    self.assertEqual(sql.count("insert into"), 1)
                    self.assertEqual([item["row_id"] for item in result["worksheet"]["line_items"]], [7, 8])
                    self.assertEqual(db.execute.call_args_list[2].args[1]["total"], 950)
                    db.commit.assert_called_once()

    def test_reject_removed_foreign_or_repeated_items_before_writes(self):
        for ids in ([7], [7, 99], [7, 8, 8], [None]):
            with self.subTest(ids=ids):
                db = Mock()
                db.execute.return_value.mappings.return_value.one_or_none.return_value = {"locationId": 2, "status": "theft_pending"}
                db.execute.return_value.scalars.return_value.all.return_value = [7, 8]
                payload = TheftWorksheetRequest(line_items=[
                    {"row_id": key, "name": "Can", "barcode": "456", "price": 5} for key in ids])
                with patch.object(repositories, "lock_theft_receipt_session", return_value=self.visit("TFT20261231035304")), self.assertRaises(HTTPException) as error:
                    save_worksheet(2115, payload, db)
                self.assertEqual(error.exception.status_code, 409)
                self.assertTrue(all(str(call.args[0]).startswith("select") for call in db.execute.call_args_list))
                db.rollback.assert_called_once()

    def test_receipt_locks_only_session(self):
        db = Mock()
        db.execute.return_value.mappings.return_value.first.return_value = self.visit()
        repositories.lock_theft_receipt_session(db, 2115)
        self.assertTrue(str(db.execute.call_args.args[0]).strip().lower().endswith("for update of s"))

    def test_permission_error_reports_table_without_account(self):
        db = Mock()
        message = "UPDATE command denied to user 'private'@'host' for table 'tds_session'"
        db.execute.side_effect = OperationalError("sql", {}, Exception(1142, message))
        payload = TheftWorksheetRequest(line_items=[{"name": "Can", "barcode": "456", "price": 7.50}])
        with patch("app.routers.theft_actions.logger.exception"), self.assertRaises(HTTPException) as error:
            save_worksheet(2115, payload, db)
        self.assertIn("UPDATE denied on table tds_session", error.exception.detail)
        self.assertNotIn("private", error.exception.detail)
        db.rollback.assert_called_once()

    def test_detail_failure_rolls_back_header(self):
        db = Mock()
        db.execute.side_effect = [Mock(**{"first.return_value": None}), Mock(), OperationalError("sql", {}, Exception(1142, "permission"))]
        payload = TheftWorksheetRequest(line_items=[{"name": "Can", "barcode": "456", "price": 7.50}])
        with patch.object(repositories, "lock_theft_receipt_session", return_value=self.visit()), \
             patch("app.routers.theft_actions.logger.exception"), self.assertRaises(HTTPException):
            save_worksheet(2115, payload, db)
        db.rollback.assert_called_once()
        db.commit.assert_not_called()

    def test_only_worksheet_json_path_is_written(self):
        db = Mock()
        repositories.save_theft_worksheet(db, 2115, {"line_items": []})
        sql, params = db.execute.call_args.args
        self.assertIn("json_set", str(sql))
        self.assertIn("$.theft_worksheet", str(sql))
        self.assertNotIn("status=", str(sql))
        self.assertEqual(json.loads(params["worksheet"]), {"line_items": []})
        db.commit.assert_called_once()

    def test_no_receipt_blocks_whatsapp(self):
        with patch.object(repositories, "lock_theft_receipt_session", return_value=self.visit()), \
             patch.object(workflow, "_whatsapp_send_text_message") as whatsapp:
            with self.assertRaisesRegex(ValueError, "Save the items"):
                workflow.trigger_theft_action_whatsapp(Mock(), session_id=1, saved_at="old", expected_total=750, message_text="test")
            whatsapp.assert_not_called()

    def test_check_details_fees_total_and_duplicate_attempts(self):
        db = Mock()
        sheet = {"receipt_number": "TFT1", "saved_at": "now", "apply_surcharge": True, "apply_flat_fee": True,
                 "line_items": [{"row_id": 7, "name": "Can", "barcode": "123", "price": 7.5, "quantity": 1}]}
        result = db.execute.return_value
        result.first.return_value = None
        rows = result.mappings.return_value.all
        rows.return_value = []
        with patch.object(repositories, "lock_theft_receipt_session", return_value={**self.visit(), "worksheet": sheet}), \
             patch.object(theft_receipts, "payments", return_value=[]) as history:
            def check(total=1363):
                return theft_receipts.require_saved(db, 1, "now", total, "stripe_charge")
            with self.assertRaises(ValueError):
                check()
            rows.return_value = [dict(RowID=7, barcode="123", text="Can", price=750, quantity=1,
                                      subtotal=750, beforetotal=750, total=1363)]
            self.assertEqual(check(), (sheet, 1363))
            history.return_value = [{"amount_sen": 500}]
            with self.assertRaisesRegex(ValueError, "balance"):
                check()
            self.assertEqual(theft_receipts.require_saved(db, 1, "now", 1363, "stripe_charge", 500)[1], 863)
            with self.assertRaisesRegex(ValueError, "latest receipt"):
                theft_receipts.require_saved(db, 1, "old", 1363, "stripe_charge")
            with self.assertRaises(ValueError):
                check(750)
            result.first.return_value = (12,)
            with self.assertRaisesRegex(ValueError, "pending"):
                check()
            result.first.return_value = None
            rows.return_value[0]["barcode"] = "changed"
            with self.assertRaises(ValueError):
                check()

    def test_no_stripe_charge_route_or_sender(self):
        from app.routers.theft_actions import router
        self.assertFalse(any(route.path.endswith("/charge") for route in router.routes))
        self.assertFalse(hasattr(workflow, "trigger_theft_action_charge"))
        self.assertFalse(hasattr(workflow, "_stripe_post"))

    def test_invalid_prices_or_quantities_are_rejected(self):
        for values in ({"price": -1}, {"price": float("nan")}, {"quantity": 0}, {"quantity": 1.5}, {"name": ""}):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                TheftActionLineItem(**{"name": "Bottle", "price": 7.5, "quantity": 1, **values})

    def test_lookup_binds_ean_and_reads_only_product(self):
        db = Mock()
        rows = Mock()
        rows.mappings.return_value.all.return_value = [
            {"name": "Bottle", "barcode": "123"},
        ]
        db.execute.return_value = rows
        with patch.object(repositories, "get_session", return_value={"id": 2115, "location_id": 2}), \
             patch.object(repositories, "_theft_product_columns", return_value={"ean": "EAN", "name": "name"}):
            result = repositories.search_theft_worksheet_items(db, 2115, "123")
        sql, params = db.execute.call_args.args
        self.assertIn("`sesamedb`.`product`", str(sql))
        self.assertNotIn("transaction", str(sql).lower())
        self.assertEqual(params["exact"], "123")
        self.assertEqual(result, [{"name": "Bottle", "barcode": "123", "price": None}])

    def test_catalog_search_uses_actual_name_columns_and_needs_no_pos_join(self):
        db = Mock()
        db.execute.return_value.mappings.return_value.all.return_value = [
            {"name": "Monster Energy", "barcode": "123"}]
        with patch.object(repositories, "get_session", return_value={"id": 2115, "location_id": 2}), \
             patch.object(repositories, "_theft_product_columns", return_value={
                 "ean": "EAN", "display name": "Display Name", "product name": "Product Name"}):
            result = repositories.search_theft_worksheet_items(db, 2115, "Monster")
        sql, params = db.execute.call_args.args
        self.assertIn("`sesamedb`.`product`", str(sql))
        self.assertIn("`Display Name`", str(sql))
        self.assertIn("`Product Name`", str(sql))
        self.assertNotIn("join", str(sql).lower())
        self.assertEqual(params["query"], "%Monster%")
        self.assertEqual(result, [{"name": "Monster Energy", "barcode": "123", "price": None}])

    def test_missing_catalog_never_falls_back_to_transaction_history(self):
        db = Mock()
        with patch.object(repositories, "get_session", return_value={"id": 2115, "location_id": 2}), \
             patch.object(repositories, "_theft_product_columns", return_value={}) as columns:
            with self.assertRaisesRegex(RuntimeError, "sesamedb.product"):
                repositories.search_theft_worksheet_items(db, 2115, "123")
        columns.assert_called_once_with(db, "product")
        db.execute.assert_not_called()

    def test_product_database_errors_are_actionable_without_leaking_sql(self):
        for code in (1054, 1142, 1267, 2013):
            with self.subTest(code=code):
                error = OperationalError("secret SQL", {}, Exception(code, "secret details"))
                db = Mock()
                with patch.object(repositories, "search_theft_worksheet_items", side_effect=error), \
                     patch("app.routers.theft_actions.logger.exception"):
                    with self.assertRaises(HTTPException) as caught:
                        search_products(2115, q="Monster", db=db)
                self.assertEqual(caught.exception.status_code, 503)
                self.assertIn(str(code), caught.exception.detail)
                self.assertNotIn("secret", caught.exception.detail)
                db.rollback.assert_called_once()
