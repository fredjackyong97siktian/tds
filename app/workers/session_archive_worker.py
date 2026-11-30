"""Bounded background offloading; no inference requests or remote deletion."""
import argparse
import json
import logging
import time

from sqlalchemy import text

from ..db import TransactionalSessionLocal
from ..services.session_archive import run_archive

logger = logging.getLogger(__name__)


def tick(*, dry_run=False):
    with TransactionalSessionLocal() as db, db.get_bind().connect() as connection:
        name = "tds_session_archive"
        acquired = connection.execute(text("select get_lock(:name, 0)"), {"name": name}).scalar() == 1
        if not acquired:
            return None
        try:
            result = run_archive(db, dry_run=dry_run)
            logger.info("Session archive batch %s", json.dumps(result))
            return result
        finally:
            connection.execute(text("select release_lock(:name)"), {"name": name})


def main():
    parser = argparse.ArgumentParser(description="Archive completed-session media to Spaces and verify before removing local copies.")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if args.once or args.dry_run:
        print(json.dumps(tick(dry_run=args.dry_run)))
        return
    while True:
        try:
            tick()
        except Exception:
            logger.exception("Session archive batch failed; local files kept for retry")
        time.sleep(300)


if __name__ == "__main__":
    main()
