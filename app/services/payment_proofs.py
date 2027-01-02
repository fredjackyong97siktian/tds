"""Number private proof files by the immutable payment order of each receipt."""
import base64
from datetime import datetime, timezone
from io import BytesIO
import re

from PIL import Image, ImageDraw, ImageFont, ImageOps
from sqlalchemy import text

from .. import repositories, spaces
from ..config import settings
from . import theft_receipts


def bank_pdf(encoded):
    data = base64.b64decode(encoded, validate=True)
    if not data or len(data) > 5 * 1024 * 1024:
        raise ValueError("Upload a non-empty file up to 5 MB.")
    if data.startswith(b"%PDF-") and b"%%EOF" in data[-1024:]:
        return data
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
            if image.width * image.height > 16000000:
                raise ValueError("Use an image up to 16 megapixels.")
            output = BytesIO()
            ImageOps.exif_transpose(image).convert("RGB").save(output, "PDF", resolution=150)
            return output.getvalue()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Use a PDF, JPEG or PNG receipt.") from exc


def stripe_pdf(row):
    page = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(page)
    draw.rectangle((0, 0, 1240, 24), fill="#037965")
    lines = [
        ("TDS  /  PAYMENT CONFIRMATION", 40),
        (f"RM {row['amount_sen'] / 100:.2f} received", 58),
        (f"Receipt: {row['receipt_number']}   /   Payment {row['sequence']}", 32),
        (f"Payment date (UTC): {row['paid_at_utc']:%Y-%m-%d %H:%M:%S}", 30),
        ("Method: Card via Stripe", 30),
        (f"PaymentIntent: {row['payment_reference']}", 26),
        (f"Charge: {row['stripe_charge_id'] or '-'}", 26),
        ("Issued by TDS. This confirms this payment only, not settlement of the full balance.", 23),
    ]
    for i, (label, size) in enumerate(lines):
        draw.text((85, 120 + 145 * i), label, font=ImageFont.load_default(size=size), fill="#153745")
    output = BytesIO()
    page.save(output, "PDF", resolution=150)
    return output.getvalue()


def object_key(row):
    if not re.fullmatch(r"TFT[0-9]+", row["receipt_number"]):
        raise ValueError("Invalid receipt number.")
    return f"theft_receipt/{row['receipt_number']}-{row['sequence']}.pdf"


def store_pdf(db, row, data):
    key = object_key(row)
    url = spaces.generate_public_object_url(key)
    # Never inherit the public-read ACL used for camera frames.
    spaces._spaces_client().put_object(Bucket=settings.spaces_bucket, Key=key, Body=data,
        ACL="private", ContentType="application/pdf", ContentDisposition="attachment",
        CacheControl="private, no-store")
    db.execute(text(f"""update {repositories._table('theft_payment_receipt')}
        set receipt_url=:url where id=:id"""), {"id": row["id"], "url": url})


def record(db, session_id, worksheet, balance, amount, method, reference, operator,
           *, action_id=None, charge_id=None, paid_at=None):
    if not 0 < amount <= balance:
        raise ValueError("Payment must be positive and cannot exceed the outstanding balance.")
    receipt = worksheet["receipt_number"]
    result = db.execute(text(f"""insert into {repositories._table('theft_payment_receipt')}
        (session_id, receipt_number, theft_action_id, payment_method, payment_reference,
         stripe_charge_id, amount_sen, paid_at_utc, recorded_by)
        values (:session, :receipt, :action, :method, :ref, :charge, :amount, :paid, :operator)
    """), {"session": session_id, "receipt": receipt, "action": action_id, "method": method,
           "ref": reference, "charge": charge_id, "amount": amount, "operator": operator,
           "paid": paid_at or datetime.now(timezone.utc).replace(tzinfo=None)})
    transaction_id = None
    if amount == balance:
        theft_receipts.mark_paid(db, receipt, worksheet["total_sen"])
        transaction_id = repositories.create_transaction(db, session_id, {
            "receipt_number": receipt, "transaction_time": datetime.now(timezone.utc),
            "total_items": sum(item["quantity"] for item in worksheet["line_items"]),
            "total_amount": worksheet["total_sen"],
            "raw_payload": {"status": "paid", "source": "theft_recovery", "line_items": worksheet["line_items"],
                            "final_payment_reference": reference},
        }, commit=False)
    return result.lastrowid, transaction_id


def get_payment(db, session_id, payment_id):
    session = repositories.get_session(db, session_id)
    summary = session.get("result_summary") or {}
    receipt = (summary.get("theft_worksheet") or {}).get("receipt_number")
    for row in theft_receipts.payments(db, session_id, receipt):
        if row["id"] == payment_id:
            return row
    raise ValueError("Payment not found for this session.")


def archive_stripe(db, session_id, payment_id):
    row = get_payment(db, session_id, payment_id)
    if row["payment_method"] != "stripe":
        raise ValueError("Only Stripe confirmations can be regenerated.")
    if not row["receipt_url"]:
        store_pdf(db, row, stripe_pdf(row))
        db.commit()
