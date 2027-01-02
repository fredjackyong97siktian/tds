import logging
import os
import re
import secrets
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from ..db import get_transaction_db
from ..services import workflow_service, theft_receipts, payment_proofs
from .. import repositories, spaces


router = APIRouter(prefix="/api/v1/sessions/{session_id}/theft-action", tags=["theft-actions"])
logger = logging.getLogger("tds.theft_actions_router")


class TheftActionLineItem(BaseModel):
    name: str = Field(min_length=1, max_length=300)
    barcode: str | None = Field(default=None, max_length=100)
    price: float = Field(ge=0, allow_inf_nan=False)
    quantity: int = Field(default=1, ge=1, le=10000)


class WorksheetLineItem(TheftActionLineItem):
    row_id: int | None = Field(default=None, gt=0, strict=True)


class TheftWorksheetRequest(BaseModel):
    line_items: list[WorksheetLineItem] = Field(min_length=1, max_length=100)
    apply_surcharge: bool = False
    apply_flat_fee: bool = False


def require_dashboard(x_tds_action_key: str = Header(default="")):
    key = os.getenv("TDS_ACTION_KEY", "")
    if len(key) < 32:
        raise HTTPException(503, "Configure TDS_ACTION_KEY on both servers.")
    if not secrets.compare_digest(key.encode(), x_tds_action_key.encode()):
        raise HTTPException(403, "Dashboard authorization required.")


class ReceiptActionRequest(BaseModel):
    saved_at: str = Field(min_length=1, max_length=64)
    expected_total: int = Field(gt=0, strict=True)
    expected_paid: int = Field(default=0, ge=0, strict=True)
    triggered_by: str | None = None


class BankPaymentRequest(ReceiptActionRequest):
    payment_sen: int = Field(gt=0, strict=True)
    reference: str = Field(min_length=1, max_length=191)
    paid_at: datetime
    proof: str = Field(min_length=1, max_length=6990508)


class TheftActionWhatsappRequest(ReceiptActionRequest):
    message_text: str = Field(min_length=1)
    recipient: str | None = Field(default=None, min_length=1, max_length=64)


@router.get("/worksheet", dependencies=[Depends(require_dashboard)])
def get_worksheet(session_id: int, db: Session = Depends(get_transaction_db)) -> dict:
    try:
        return workflow_service.get_theft_action_worksheet(db, session_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/access")
def get_access(session_id: int, db: Session = Depends(get_transaction_db)) -> dict:
    try:
        access = workflow_service.get_theft_action_access(db, session_id)
        try:
            return {**access, "linked": repositories.linked_entry_access(db, access)}
        except SQLAlchemyError:
            db.rollback()
            logger.exception("Linked identity lookup failed: session_id=%s", session_id)
            return {**access, "linked_error": "Cannot load linked identities. Check SELECT access to entrylink, fingerprint and phonenumber."}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Theft entry access lookup failed: session_id=%s", session_id)
        raise HTTPException(status_code=503, detail="Could not read entry access status. Check database SELECT access to fingerprint/phonenumber and the API logs.") from exc


@router.get("/fallback-phone")
def get_fallback_phone(session_id: int, db: Session = Depends(get_transaction_db)) -> dict:
    phone_number = workflow_service.resolve_theft_action_fallback_phone(db, session_id)
    return {"session_id": session_id, "phone_number": phone_number}


@router.put("/worksheet", dependencies=[Depends(require_dashboard)])
def save_worksheet(session_id: int, payload: TheftWorksheetRequest, db: Session = Depends(get_transaction_db)) -> dict:
    try:
        worksheet = {**payload.model_dump(), "saved_at": datetime.now(timezone.utc).isoformat()}
        worksheet["receipt_number"] = theft_receipts.write_pending(db, session_id, worksheet)
        repositories.save_theft_worksheet(db, session_id, worksheet)
        return {"status": "saved", "worksheet": worksheet, "charged": False,
                "receipt_number": worksheet["receipt_number"]}
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except theft_receipts.ReceiptConflict as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        code = getattr(getattr(exc, "orig", None), "args", (None,))[0]
        logger.exception("Pending theft receipt failed: session_id=%s", session_id)
        if code == 1062:
            raise HTTPException(status_code=409, detail="Duplicate receipt or item. Check the existing receipt before retrying.") from exc
        reason = "Check the API logs."
        if code in (1142, 1143):
            reason = "Permission denied. Check the API logs for the affected table."
            denied = re.match(
                r"^(SELECT|UPDATE|INSERT|LOCK TABLES) command denied .*?for table ['`]?([\w.]+)['`]?\s*$",
                str(exc.orig.args[1]) if len(exc.orig.args) > 1 else "",
                re.IGNORECASE,
            )
            if denied:
                reason = f"{denied[1]} denied on table {denied[2]}."
        raise HTTPException(status_code=503, detail=f"Receipt save failed (MySQL {code}). {reason}") from exc


@router.get("/products")
def search_products(session_id: int, q: str = Query(min_length=2, max_length=100), db: Session = Depends(get_transaction_db)) -> dict:
    try:
        if len(q.strip()) < 2:
            raise HTTPException(status_code=422, detail="Enter at least two characters.")
        return {"items": repositories.search_theft_worksheet_items(db, session_id, q.strip()), "source": "product"}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        args = getattr(getattr(exc, "orig", None), "args", ())
        code = args[0] if args and isinstance(args[0], int) else None
        logger.exception("Theft product search failed: session_id=%s database_code=%s", session_id, code)
        if code in {1142, 1143, 1227}:
            message = "Product search database permission denied. Check SELECT access to sesamedb.product."
        elif code in {1054, 1146, 1267}:
            message = "Product search database schema mismatch. Check the product table columns in the API logs."
        elif code in {1205, 1213, 2003, 2006, 2013}:
            message = "Product search database is busy or disconnected. Please retry shortly."
        else:
            message = "Product search database query failed. Check the API logs; manual item entry remains available."
        raise HTTPException(status_code=503, detail=f"{message} (MySQL {code if code is not None else 'unknown'})") from exc
    except RuntimeError as exc:
        logger.exception("Theft product search configuration failed: session_id=%s", session_id)
        raise HTTPException(status_code=503, detail="Product catalog unavailable. Check SELECT access to sesamedb.product and its EAN/product-name columns. You can still enter items manually.") from exc


@router.post("/bank", dependencies=[Depends(require_dashboard)])
def bank_payment(session_id: int, payload: BankPaymentRequest, db: Session = Depends(get_transaction_db)):
    try:
        if not payload.reference.strip() or not payload.paid_at.tzinfo or payload.paid_at > datetime.now(timezone.utc):
            raise ValueError("Provide the bank reference and actual transfer time, not a future time.")
        pdf = payment_proofs.bank_pdf(payload.proof)
        worksheet, balance = theft_receipts.require_saved(
            db, session_id, payload.saved_at, payload.expected_total, "bank_transfer", payload.expected_paid)
        payment_id, _ = payment_proofs.record(
            db, session_id, worksheet, balance, payload.payment_sen, "bank_transfer",
            payload.reference.strip(), payload.triggered_by or "dashboard",
            paid_at=payload.paid_at.astimezone(timezone.utc).replace(tzinfo=None))
        payment_proofs.store_pdf(db, payment_proofs.get_payment(db, session_id, payment_id), pdf)
        db.commit()
        return {"status": "success", "payment_id": payment_id}
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, "Could not record payment. Check for a duplicate bank reference.") from exc
    except (ValueError, theft_receipts.ReceiptConflict) as exc:
        db.rollback()
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        db.rollback()
        logger.exception("Bank payment upload failed for session %s", session_id)
        raise HTTPException(503, "Could not save bank proof. Refresh payment history before retrying.") from exc


@router.post("/payments/{payment_id}/receipt", dependencies=[Depends(require_dashboard)])
def download_receipt(session_id: int, payment_id: int, db: Session = Depends(get_transaction_db)):
    try:
        row = payment_proofs.get_payment(db, session_id, payment_id)
        if not row["receipt_url"]:
            payment_proofs.archive_stripe(db, session_id, payment_id)
        return {"url": spaces.generate_presigned_download_url(payment_proofs.object_key(row), 120)}
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        logger.exception("Proof unavailable for payment %s", payment_id)
        raise HTTPException(503, "Receipt unavailable. Retry the download, not the payment.") from exc


@router.post("/whatsapp", dependencies=[Depends(require_dashboard)])
def send_whatsapp(
    session_id: int,
    payload: TheftActionWhatsappRequest,
    db: Session = Depends(get_transaction_db),
) -> dict:
    try:
        return workflow_service.trigger_theft_action_whatsapp(
            db,
            session_id=session_id,
            message_text=payload.message_text,
            expected_paid=payload.expected_paid,
            saved_at=payload.saved_at,
            expected_total=payload.expected_total,
            recipient=payload.recipient,
            triggered_by=payload.triggered_by,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Theft action WhatsApp send failed for session_id=%s", session_id)
        raise HTTPException(status_code=500, detail=f"Theft action WhatsApp send failed: {exc}") from exc
