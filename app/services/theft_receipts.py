"""Write the pending POS receipt in the worksheet's database transaction."""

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
    before = sum(line["subtotal"] for line in lines)
    surcharge = (before * 15 + 50) // 100 if worksheet["apply_surcharge"] else 0
    total = before + surcharge + (500 if worksheet["apply_flat_fee"] else 0)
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
            where receiptNumber=:receipt for update"""), params).mappings().one_or_none()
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
