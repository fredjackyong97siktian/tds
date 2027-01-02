"""Write the pending POS receipt in the worksheet's database transaction."""

import json
from datetime import timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

from sqlalchemy import text

from .. import repositories
from ..config import settings


class ReceiptConflict(Exception):
    pass


def receipt_lines(items):
    lines = []
    for item in items:
        barcode = (item.get("barcode") or "").strip()
        price = Decimal(str(item["price"])) * 100
        name = item["name"].strip()
        if not name or not barcode:
            raise ValueError("Each item needs a product name and barcode.")
        if len(name) > 100 or len(barcode) > 20:
            raise ValueError("Product names must be at most 100 characters and barcodes at most 20.")
        if price <= 0 or price != int(price):
            raise ValueError("Enter a positive RM price with at most two decimal places.")
        lines.append({"barcode": barcode, "name": name, "price": int(price), "quantity": item["quantity"],
                      "subtotal": int(price) * item["quantity"]})
    return lines


def totals(worksheet, lines):
    before = sum(line["subtotal"] for line in lines)
    surcharge = (before * 15 + 50) // 100 if worksheet["apply_surcharge"] else 0
    return before, before + surcharge + (500 if worksheet["apply_flat_fee"] else 0)


def verified_total(db, location_id, worksheet, *, lock=False):
    """Only enable actions for an intact pending receipt and its exact saved rows."""
    if not worksheet or not worksheet.get("receipt_number") or not worksheet.get("line_items"):
        return None
    header = repositories._qualified_paid_table(settings.paid_transaction_table_name)
    detail = repositories._qualified_paid_table(settings.paid_transaction_detail_table_name)
    suffix = " for update" if lock else ""
    rows = db.execute(text(f"""
        select t.total, t.beforetotal, d.RowID, d.barcode, d.`text`, d.price, d.quantity, d.subtotal
        from {header} t join {detail} d on d.receiptNumber=t.receiptNumber
        where t.receiptNumber=:receipt and t.locationId=:location and t.status='theft_pending'
          and coalesce(t.isRefund,0)=0 and coalesce(d.isRefund,0)=0{suffix}
    """), {"receipt": worksheet["receipt_number"], "location": location_id}).mappings().all()
    items = worksheet["line_items"]
    if not rows or len(rows) != len(items):
        return None
    lines = receipt_lines(items)
    expected = {item.get("row_id"): line for item, line in zip(items, lines, strict=True)}
    for row in rows:
        if expected.get(row["RowID"]) != dict(barcode=row["barcode"], name=row["text"],
                price=row["price"], quantity=row["quantity"], subtotal=row["subtotal"]):
            return None
    if totals(worksheet, lines) != (rows[0]["beforetotal"], rows[0]["total"]):
        return None
    return rows[0]["total"]


def payments(db, session_id, receipt):
    if not receipt:
        return []
    rows = db.execute(text(f"""
        select id, session_id, receipt_number, payment_method, payment_reference, stripe_charge_id,
               amount_sen, paid_at_utc, receipt_url, theft_action_id
        from {repositories._table('theft_payment_receipt')}
        where receipt_number=:receipt order by id
    """), {"receipt": receipt}).mappings().all()
    if any(row["session_id"] != session_id for row in rows):
        raise ValueError("Receipt belongs to another session. Review payment history.")
    return [dict(row, sequence=i) for i, row in enumerate(rows, 1)]


def require_saved(db, session_id, saved_at, expected_total, action_type, expected_paid=0):
    visit = repositories.lock_theft_receipt_session(db, session_id)
    worksheet = visit.get("worksheet") or {}
    if isinstance(worksheet, str):
        worksheet = json.loads(worksheet)
    if not worksheet or worksheet.get("saved_at") != saved_at:
        raise ValueError("Save the items first or refresh to review the latest receipt.")
    amount = verified_total(db, visit["location_id"], worksheet, lock=True)
    if not amount or amount != expected_total:
        raise ValueError("Receipt items or total changed or are missing. Refresh before continuing.")
    # The session lock serializes this check with insertion of the pending action.
    if db.execute(text(f"""
        select a.id from {repositories._table('theft_action')} a
        where a.session_id=:session and (
            (a.action_type='whatsapp_message' and :action='whatsapp_message' and a.status in ('pending','success'))
            or (a.action_type='stripe_charge' and (a.status='pending' or (a.status='success' and not exists (
                select 1 from {repositories._table('theft_payment_receipt')} p
                where p.theft_action_id=a.id and p.receipt_number=:receipt
            )))))
        limit 1 for update
    """), {"session": session_id, "action": action_type, "receipt": worksheet["receipt_number"]}).first():
        raise ValueError("An action is pending or already completed. Check action history.")
    history = payments(db, session_id, worksheet["receipt_number"])
    paid = sum(row["amount_sen"] for row in history)
    if paid != expected_paid or paid >= amount:
        raise ValueError("Payment balance has changed. Refresh before continuing.")
    worksheet["total_sen"] = amount
    return worksheet, amount - paid


def mark_paid(db, receipt, amount):
    header = repositories._qualified_paid_table(settings.paid_transaction_table_name)
    result = db.execute(text(f"""update {header} set status='theft_paid'
        where receiptNumber=:receipt and status='theft_pending' and total=:amount"""),
        {"receipt": receipt, "amount": amount})
    if result.rowcount != 1:
        raise ReceiptConflict("Payment needs reconciliation. Do not retry.")


def write_pending(db, session_id, worksheet):
    lines = receipt_lines(worksheet["line_items"])
    visit = repositories.lock_theft_receipt_session(db, session_id)
    entered = visit["trigger_time"]
    machine = (visit["location_name"] or "").split(",", 1)[0].strip()
    if not entered or not machine:
        raise ValueError("Entry time and location name are required.")
    zone = ZoneInfo(settings.time_period_timezone)
    local = entered.astimezone(zone) if entered.tzinfo else entered.replace(tzinfo=zone)
    receipt = local.strftime("TFT%Y%m%d%H%M%S")
    before, total = totals(worksheet, lines)
    worksheet["total_sen"] = total
    if total > 2_147_483_647:
        raise ValueError("Total exceeds the POS receipt limit.")
    params = {"receipt": receipt, "machine": machine, "location": visit["location_id"],
              "entered": local.astimezone(timezone.utc).replace(tzinfo=None),
              "epoch": str(int(local.timestamp())), "before": before, "total": total}
    header = repositories._qualified_paid_table(settings.paid_transaction_table_name)
    detail = repositories._qualified_paid_table(settings.paid_transaction_detail_table_name)
    previous = visit.get("receipt_number")
    supplied = [item["row_id"] for item in worksheet["line_items"] if item.get("row_id") is not None]
    if len(supplied) != len(set(supplied)) or (not previous and supplied):
        raise ReceiptConflict("Invalid or repeated item IDs. Refresh the worksheet.")
    if previous and previous != receipt:
        raise ReceiptConflict("The session entry time changed. Review its existing receipt before saving.")
    if previous:
        row = db.execute(text(f"""select status, locationId from {header}
            where receiptNumber=:receipt and not exists (
                select 1 from {repositories._table('theft_action')}
                where session_id=:session and action_type='stripe_charge' and status in ('pending','success')
            ) and not exists (
                select 1 from {repositories._table('theft_payment_receipt')} where receipt_number=:receipt
            ) for update"""), {**params, "session": session_id}).mappings().one_or_none()
        if not row or row["status"] != "theft_pending" or row["locationId"] != visit["location_id"]:
            raise ReceiptConflict("The linked receipt is missing, changed location or is no longer pending.")
        saved = db.execute(text(f"""select RowID from {detail}
            where receiptNumber=:receipt for update"""), params).scalars().all()
        if set(saved) != set(supplied):
            raise ReceiptConflict("Saved items cannot be removed or replaced. Refresh the worksheet to see all items.")
        db.execute(text(f"""update {header} set beforetotal=:before, total=:total
            where receiptNumber=:receipt and status='theft_pending'"""), params)
    else:
        # Never adopt another session's receipt, even if its entry time matches.
        if db.execute(text(f"select 1 from {header} where receiptNumber=:receipt limit 1 for update"),
                      {"receipt": receipt}).first() is not None:
            raise ReceiptConflict("That entry timestamp already has a receipt. No items were overwritten.")
        db.execute(text(f"""insert into {header}
            (receiptNumber, locationId, machineName, `timestamp`, timestampEpoch, beforetotal, total, status)
            values (:receipt, :location, :machine, :entered, :epoch, :before, :total, 'theft_pending')"""), params)
    for item, line in zip(worksheet["line_items"], lines, strict=True):
        values = {**line, "receipt": receipt}
        if item.get("row_id") is not None:
            db.execute(text(f"""update {detail}
                set barcode=:barcode, `text`=:name, price=:price, quantity=:quantity,
                    subtotal=:subtotal, updatedAt=utc_timestamp()
                where receiptNumber=:receipt and RowID=:row_id"""),
                {**values, "row_id": item["row_id"]})
        else:
            result = db.execute(text(f"""insert into {detail}
                (receiptNumber, barcode, `text`, price, quantity, subtotal, theftTime, createdAt, updatedAt)
                values (:receipt, :barcode, :name, :price, :quantity, :subtotal, :entered, utc_timestamp(), utc_timestamp())"""),
                {**values, "entered": params["entered"]})
            if not result.lastrowid:
                raise ReceiptConflict("Could not link the new receipt item. Nothing was saved.")
            item["row_id"] = int(result.lastrowid)
    return receipt
