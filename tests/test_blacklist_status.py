import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException
from sqlalchemy.exc import OperationalError

from app import repositories
from app.routers import blacklist
from app.schemas import UpdateEntryStatusRequest


class BlacklistStatusTests(unittest.TestCase):
    def test_blacklist_options_use_row_id_when_whitelist_uses_fingerprint_value(self):
        source = {"table_name": "fingerprint", "id_column": "id", "value_column": "fingerprint",
                  "label_column": "fingerprint", "display_column": "fingerprint"}
        for for_status_update, expected in ((True, "id"), (False, "fingerprint")):
            with self.subTest(for_status_update=for_status_update):
                db = Mock()
                db.execute.return_value.mappings.return_value.all.return_value = []
                with patch.object(repositories, "_whitelist_source_config", return_value=source):
                    repositories.list_whitelist_source_options(db, "entrylogs", search="example",
                        for_status_update=for_status_update)
                sql, params = db.execute.call_args.args
                self.assertIn(f"select cast({expected} as char) as value", str(sql))
                self.assertIn(f"where {expected} is not null", str(sql))
                self.assertEqual(params["search_value"], "%example%")

    def test_blacklist_route_requests_status_ids_not_whitelist_values(self):
        with patch.object(repositories, "list_whitelist_source_options", return_value=[]) as options:
            blacklist.list_source_options(method="entrylogs", search="example", limit=20, db=Mock())
        self.assertTrue(options.call_args.kwargs["for_status_update"])

    def test_block_and_unblock_are_read_back_before_commit(self):
        for status in ("ACCESS", "BLOCKED", "DEMANDING"):
            db = Mock()
            db.execute.return_value.rowcount = 0
            db.execute.return_value.mappings.return_value.first.side_effect = lambda: {
                "entry_id": "7", "display_value": "example-fingerprint", "status": status,
            }
            result = repositories.update_entry_status(db, method="entrylogs", entry_id="7", status_value=status)
            self.assertEqual(result["status"], status)
            self.assertEqual(db.execute.call_args_list[0].args[1]["status"], status)
            db.commit.assert_called_once()
            db.rollback.assert_not_called()

    def test_failed_readback_rolls_back_instead_of_leaving_committed_update(self):
        db = Mock()
        db.execute.side_effect = [Mock(), RuntimeError("readback failed")]
        with self.assertRaisesRegex(RuntimeError, "readback failed"):
            repositories.update_entry_status(db, method="entrylogs", entry_id="7", status_value="ACCESS")
        db.commit.assert_not_called()
        db.rollback.assert_called_once()

    def test_missing_entry_and_rejected_status_are_not_committed(self):
        for row in (None, {"status": "BLOCKED"}):
            db = Mock()
            db.execute.return_value.mappings.return_value.first.return_value = row
            with self.assertRaises(ValueError):
                repositories.update_entry_status(db, method="entrylogs", entry_id="7", status_value="ACCESS")
            db.commit.assert_not_called()
            db.rollback.assert_called_once()

    def test_database_errors_return_actionable_sanitized_details(self):
        for code, message, expected_status in ((1142, "UPDATE access", 500), (1205, "Database busy", 503),
                                                (1265, "allowed values", 500), (2013, "connection failed", 503)):
            with self.subTest(code=code):
                error = OperationalError("private SQL", {}, Exception(code, "private database message"))
                with patch.object(repositories, "update_entry_status", side_effect=error), \
                     patch.object(blacklist.logger, "error"):
                    with self.assertRaises(HTTPException) as caught:
                        blacklist.update_status(UpdateEntryStatusRequest(method="entrylogs", entry_id="7", status="ACCESS"), db=Mock())
                self.assertEqual(caught.exception.status_code, expected_status)
                self.assertIn(message, caught.exception.detail)
                self.assertIn(str(code), caught.exception.detail)
                self.assertNotIn("private", caught.exception.detail)
