#!/usr/bin/env python3
"""Generate the synthetic Citebase demo packets and reference answers.

Every company, person, number and document here is invented for this
project. Run: python tools/generate_packets.py
Outputs: documents/packet_alder/, documents/packet_copper/, golden/
"""

from __future__ import annotations

import io
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ALDER = ROOT / "documents" / "packet_alder"
COPPER = ROOT / "documents" / "packet_copper"
GOLDEN = ROOT / "golden"

EXPORTER = "KAVARA VALLEY EXPORTS LTD"
ALDER_NAME = "ALDER AND VINE IMPORTS, INC."
COPPER_NAME = "COPPERLINE PROVISIONS LLC"


def font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                pass
    return ImageFont.load_default()


def render_page(lines: list[str], *, width: int = 1240, height: int = 1754) -> Image.Image:
    img = Image.new("RGB", (width, height), (252, 250, 244))
    draw = ImageDraw.Draw(img)
    y = 90
    for i, line in enumerate(lines):
        draw.text((90, y), line, fill=(30, 30, 34), font=font(40 if i == 0 else 30))
        y += 64 if i == 0 else 52
    return img


def messy(img: Image.Image, *, angle: float, stamp: str | None, fade: bool) -> Image.Image:
    rng = random.Random(42)
    if fade:
        img = img.point(lambda v: int(150 + v * 0.4))
    draw = ImageDraw.Draw(img, "RGBA")
    if stamp:
        x, y = img.width - 520, 420
        draw.rounded_rectangle((x, y, x + 430, y + 130), radius=18, outline=(170, 40, 40, 200), width=6)
        draw.text((x + 30, y + 40), stamp, fill=(170, 40, 40, 200), font=font(44))
    for _ in range(2600):
        x, y = rng.randrange(img.width), rng.randrange(img.height)
        draw.point((x, y), fill=(120, 120, 120, 90))
    img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(226, 222, 210))
    return img.filter(ImageFilter.GaussianBlur(0.7))


def write_text_pdf(path: Path, lines: list[str]) -> None:
    """Minimal born-digital PDF with a real text layer."""
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    stream = ["BT /F1 13 Tf 56 780 Td 19 TL"]
    for i, line in enumerate(lines):
        if i:
            stream.append("T*")
        stream.append(f"({esc(line)}) Tj")
    stream.append("ET")
    body = "\n".join(stream).encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(body)).encode() + b" >>\nstream\n" + body + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))


def write_image_pdf(path: Path, images: list[Image.Image]) -> None:
    buf = io.BytesIO()
    images[0].save(buf, format="PDF", save_all=True, append_images=images[1:], resolution=150)
    path.write_bytes(buf.getvalue())


D01_LINES = [
    "COMMERCIAL INVOICE",
    "Invoice No: KAV-INV-2027-0117",
    "Date: 2027-01-17",
    f"Exporter: {EXPORTER}",
    f"Consignee: {ALDER_NAME}",
    "Incoterms: CFR",
    "Currency: USD",
    "Port of Loading: Kavara Port",
    "Port of Discharge: Northgate Terminal",
    "Country of Origin: TN",
    "Goods:",
    "KV-OL-2L | Olive oil 2L tins | 1,200 CTN | 1,200 PCS | unit 13.75 | total 16,500.00 | net 6,000 KG | gross 6,300 KG",
    "KV-DT-500 | Pitted dates 500g boxes | 900 CTN | 10,800 PCS | unit 3.20 | total 34,560.00 | net 10,800 KG | gross 11,700 KG",
    "Total Packages: 2,100",
    "Net Weight: 16,800 KG",
    "Gross Weight: 18,000 KG",
    "Total Amount: 51,060.00",
    "Container: TRLU8841201",
]

E01_LINES = [
    "COMMERCIAL INVOICE",
    "Invoice No: KAV-INV-2027-0130",
    "Date: 2027-01-30",
    f"Exporter: {EXPORTER}",
    f"Consignee: {COPPER_NAME}",
    "Incoterms: CFR",
    "Currency: USD",
    "Port of Loading: Kavara Port",
    "Port of Discharge: Copperline Dock",
    "Country of Origin: TN",
    "Goods:",
    "KV-OL-2L | Olive oil 2L tins | 1,400 CTN | 1,400 PCS | unit 14.90 | total 20,860.00 | net 7,000 KG | gross 7,630 KG",
    "KV-DT-500 | Pitted dates 500g boxes | 300 CTN | 3,600 PCS | unit 3.43 | total 12,360.00 | net 3,600 KG | gross 3,870 KG",
    "Total Packages: 1,700",
    "Net Weight: 10,600 KG",
    "Gross Weight: 11,500 KG",
    "Total Amount: 33,220.00",
    "Container: TRLU8841217",
]

D02_LINES = [
    "COMMERCIAL INVOICE",
    "Invoice No: KAV-INV-2027-0121",
    "Date: 2027-01-21",
    f"Exporter: {EXPORTER}",
    f"Consignee: {ALDER_NAME}",
    "Currency: EUR",
    "KV-OL-2L  1,000 CTN  total EUR 12,700.00",
    "Total Packages: 1,000",
    "Net Weight: 5,000 KG",
    "Gross Weight: 5,450 KG",
    "Total Amount: 12,700.00",
]

D04_LINES = [
    "BILL OF LADING",
    "MBL No: TRLV8841207",
    "Date: 2027-01-19",
    f"Exporter: {EXPORTER}",
    f"Consignee: {ALDER_NAME}",
    "Carrier: Transrail Ocean Lines",
    "Vessel: MV Kavara Star",
    "Port of Loading: Kavara Port",
    "Port of Discharge: Northgate Terminal",
    "Container: TRLU8841201  Seal: SL884120",
    "Total Packages: 3,100",
    "Gross Weight: 23,450 KG",
]

COO_LINES = [
    "CERTIFICATE OF ORIGIN",
    "Document No: COO-2027-0417",
    "Date: 2027-01-18",
    f"Exporter: {EXPORTER}",
    f"Consignee: {ALDER_NAME}",
    "Country of Origin: TN",
    "KV-OL-2L Olive oil 2L tins",
    "KV-DT-500 Pitted dates 500g boxes",
]

COA_LINES = [
    "CERTIFICATE OF ANALYSIS",
    "Document No: COA-2027-0418",
    "Date: 2027-01-18",
    "Lot: LOT-2027-0117-A  KV-OL-2L  acidity 0.4%",
    "Lot: LOT-2027-0117-B  KV-DT-500  moisture 18%",
]

E02_LINES = [
    "PACKING LIST",
    "Packing List No: KAV-PL-2027-0130",
    "Date: 2027-01-30",
    f"Exporter: {EXPORTER}",
    f"Consignee: {COPPER_NAME}",
    "KV-OL-2L  1,400 CTN  net 7,000 KG  gross 7,630 KG",
    "KV-DT-500  300 CTN  net 3,600 KG  gross 3,870 KG",
    "Total Packages: 1,700",
    "Net Weight: 10,600 KG",
    "Gross Weight: 11,500 KG",
]


def write_xlsx(path: Path) -> None:
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "PACKING LIST"
    rows = [
        ["PACKING LIST"],
        ["Packing List No:", "KAV-PL-2027-0117"],
        ["Date:", "2027-01-17"],
        ["Exporter:", EXPORTER],
        ["Consignee:", ALDER_NAME],
        [],
        ["Reference", "Description", "Cartons", "Pieces", "Net KG", "Gross KG"],
        ["KV-OL-2L", "Olive oil 2L tins", 1200, 1200, 6000, 6300],
        ["KV-DT-500", "Pitted dates 500g boxes", 900, 10800, 10800, 11700],
        ["KV-AL-10K", "Almonds 10kg sacks", 100, 100, 1000, 1040],
        [],
        ["TOTAL", "", "=SUM(C8:C10)", "=SUM(D8:D10)", "=SUM(E8:E10)", "=SUM(F8:F10)"],
        ["Total Packages:", 2200],
        ["Net Weight (KG):", 17800],
        ["Gross Weight (KG):", 19040],
    ]
    for row in rows:
        ws.append(row)
    summary = wb.create_sheet("SUMMARY")
    summary.append(["Summary (forwarder copy)"])
    summary.append(["Reference", "Cartons", "Net KG", "Gross KG"])
    summary.append(["KV-OL-2L", 1200, 6000, 6300])
    summary.append(["KV-DT-500", 900, 10800, 11700])
    summary.append(["KV-AL-10K", 100, 600, 640])  # net disagrees with detail sheet
    summary.append(["TOTAL", 2200, 17400, 18640])
    wb.save(path)


def golden_invoice(file: str, number: str, date: str, consignee: str,
                   goods: list[dict], packages: int, net: float, gross: float,
                   total: float) -> dict:
    return {
        "file": file, "pages": [1], "document_type": "commercial_invoice",
        "document_number": number, "document_date": date,
        "exporter": {"name": EXPORTER, "address": None, "country": None},
        "consignee": {"name": consignee, "address": None, "country": None},
        "incoterms": "CFR", "currency": "USD", "total_amount": total,
        "total_packages": packages, "net_weight": net, "gross_weight": gross,
        "weight_unit": "KG", "goods": goods,
    }


def good(ref: str, desc: str, ctn: int, pcs: int, unit: float, total: float,
         net: float, gross: float) -> dict:
    return {
        "reference": ref, "description": desc, "package_count": ctn,
        "package_type": "CTN", "quantity_pieces": pcs, "unit_price": unit,
        "total_price": total, "net_weight": net, "gross_weight": gross,
        "weight_unit": "KG",
    }


def main() -> None:
    for d in (ALDER, COPPER, GOLDEN):
        d.mkdir(parents=True, exist_ok=True)

    write_text_pdf(ALDER / "D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf", D01_LINES)
    messy(render_page(D02_LINES), angle=3.2, stamp="RECEIVED", fade=False).save(
        ALDER / "D-02_Invoice_photo_KAV-INV-2027-0121.jpg", quality=82)
    write_xlsx(ALDER / "D-03_Packing_List_KAV-PL-2027-0117.xlsx")
    write_image_pdf(ALDER / "D-04_Bill_of_Lading_TRLV8841207_scan.pdf",
                    [messy(render_page(D04_LINES), angle=1.4, stamp="ON BOARD", fade=True)])
    write_image_pdf(ALDER / "D-05_Forwarder_scan_COO_and_CoA.pdf", [
        messy(render_page(COO_LINES), angle=0.8, stamp=None, fade=True),
        messy(render_page(COA_LINES), angle=-1.1, stamp="LAB COPY", fade=True),
        messy(render_page(COA_LINES + ["Page 3: method notes"]), angle=0.5, stamp=None, fade=True),
    ])

    write_text_pdf(COPPER / "E-01_Commercial_Invoice_KAV-INV-2027-0130.pdf", E01_LINES)
    messy(render_page(E02_LINES), angle=2.6, stamp=None, fade=True).save(
        COPPER / "E-02_Packing_List_scan.png")

    (GOLDEN / "D-01.json").write_text(json.dumps(golden_invoice(
        "D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf", "KAV-INV-2027-0117",
        "2027-01-17", ALDER_NAME,
        [good("KV-OL-2L", "Olive oil 2L tins", 1200, 1200, 13.75, 16500.0, 6000.0, 6300.0),
         good("KV-DT-500", "Pitted dates 500g boxes", 900, 10800, 3.20, 34560.0, 10800.0, 11700.0)],
        2100, 16800.0, 18000.0, 51060.0), indent=2))
    (GOLDEN / "E-01.json").write_text(json.dumps(golden_invoice(
        "E-01_Commercial_Invoice_KAV-INV-2027-0130.pdf", "KAV-INV-2027-0130",
        "2027-01-30", COPPER_NAME,
        [good("KV-OL-2L", "Olive oil 2L tins", 1400, 1400, 14.90, 20860.0, 7000.0, 7630.0),
         good("KV-DT-500", "Pitted dates 500g boxes", 300, 3600, 3.43, 12360.0, 3600.0, 3870.0)],
        1700, 10600.0, 11500.0, 33220.0), indent=2))
    print("packets written to", ALDER, "and", COPPER)


if __name__ == "__main__":
    main()
