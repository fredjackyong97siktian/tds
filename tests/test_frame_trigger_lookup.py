import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import repositories
from app.db import get_transaction_db
from app.routers import frames


class FrameTriggerLookupTests(unittest.TestCase):
    def test_exact_trigger_set_is_filtered_in_sql_before_pagination(self):
        db = Mock()
        db.info = {"view_location_id": 2}
        with patch.object(repositories, "_fetch_all_dicts", return_value=[]):
            repositories.list_trigger_frame_assets(db, trigger_ids=[21737, 21738, 21737], limit=500)
        sql, params = db.execute.call_args.args
        self.assertIn("fa.trigger_id in", str(sql))
        self.assertIn("fa.location_id = :location_id", str(sql))
        self.assertIn("fa.status <> 'deleted'", str(sql))
        self.assertEqual(params["trigger_ids"], [21737, 21738])
        self.assertEqual(params["location_id"], 2)
        self.assertLess(str(sql).index("fa.trigger_id in"), str(sql).index("limit :limit"))

    def test_empty_trigger_set_never_fetches_unfiltered_history(self):
        db = Mock()
        self.assertEqual(repositories.list_trigger_frame_assets(db, trigger_ids=[]), [])
        db.execute.assert_not_called()

    def test_http_route_validates_and_forwards_ids(self):
        app = FastAPI()
        app.include_router(frames.router)
        app.dependency_overrides[get_transaction_db] = lambda: Mock()
        with TestClient(app) as client, patch.object(repositories, "list_trigger_frame_assets", return_value=[]) as query:
            response = client.get("/api/v1/frames/assets/for-triggers?trigger_ids=21737&trigger_ids=21738&offset=500")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(query.call_args.kwargs, {"trigger_ids": [21737, 21738], "limit": 500, "offset": 500})
            query.reset_mock()
            for params in ({}, {"trigger_ids": 0}, {"trigger_ids": "bad"}, {"trigger_ids": list(range(1, 102))}):
                self.assertEqual(client.get("/api/v1/frames/assets/for-triggers", params=params).status_code, 422)
            query.assert_not_called()
