import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from .. import repositories
from ..db import get_transaction_db
from ..schemas import BlockedEntryResponse, UpdateEntryStatusRequest, WhitelistSourceOption


router = APIRouter(prefix="/api/v1/blacklist", tags=["blacklist"])
logger = logging.getLogger(__name__)


@router.get("/_debug/entrylogs-status-counts")
def debug_entrylogs_status_counts(db: Session = Depends(get_transaction_db)) -> dict:
    return repositories.debug_entrylogs_status_counts(db)


@router.get("", response_model=list[BlockedEntryResponse])
def list_blacklist(db: Session = Depends(get_transaction_db)) -> list[BlockedEntryResponse]:
    rows = repositories.list_blocked_entries(db)
    return [BlockedEntryResponse(**row) for row in rows]


@router.patch("/status", response_model=BlockedEntryResponse)
def update_status(payload: UpdateEntryStatusRequest, db: Session = Depends(get_transaction_db)) -> BlockedEntryResponse:
    try:
        row = repositories.update_entry_status(
            db,
            method=payload.method,
            entry_id=payload.entry_id,
            status_value=payload.status,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        args = getattr(getattr(exc, "orig", None), "args", ())
        code = args[0] if args and isinstance(args[0], int) else None
        logger.error("Blacklist status update failed: method=%s database_code=%s", payload.method, code, exc_info=True)
        table = repositories._whitelist_source_config(payload.method)["table_name"]
        if code in {1142, 1143, 1227}:
            detail = f"Database permission denied (MySQL {code}). The API database user needs UPDATE access to the status column in {table}."
        elif code in {1205, 1213}:
            detail = f"Database busy (MySQL {code}). The status update could not complete. Refresh the entry and try again."
        elif code in {1265, 1366, 3819, 4025}:
            detail = f"Database rejected status {payload.status} for {table} (MySQL {code}). Check the status column's allowed values and constraints."
        elif code in {2003, 2006, 2013}:
            detail = f"Database connection failed (MySQL {code}). Refresh the entry to verify its current status before retrying."
        else:
            detail = f"Could not save the entry status (database error{f' {code}' if code else ''}). Check the API server logs."
        raise HTTPException(status_code=503 if code in {1205, 1213, 2003, 2006, 2013} else 500, detail=detail) from exc
    return BlockedEntryResponse(**row)


@router.get("/source-options", response_model=list[WhitelistSourceOption])
def list_source_options(
    method: str = Query(pattern="^(qrentry|entrylogs)$"),
    search: str | None = Query(default=None, max_length=255),
    limit: int = Query(default=200, ge=1, le=500),
    db: Session = Depends(get_transaction_db),
) -> list[WhitelistSourceOption]:
    try:
        rows = repositories.list_whitelist_source_options(db, method, search=search, limit=limit, for_status_update=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return [WhitelistSourceOption(**row) for row in rows]
