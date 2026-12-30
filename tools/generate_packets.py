#!/usr/bin/env python3
"""Generate the synthetic Citebase demo packets and reference answers.

Every company, person, number and document here is invented for this
project. The packets are deliberately dense and messy: letterheads, tax
ids, line-item tables, bank details, stamps over text, handwritten
corrections, skewed scans, a non-document separator page, mixed units
and currencies, and a few planted discrepancies that reconciliation
must catch, plus equivalent values it must not flag.

Run: python tools/generate_packets.py
Outputs: documents/packet_alder/, documents/packet_copper/, golden/
"""

from __future__ import annotations

import io
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ALDER = ROOT / "documents" / "packet_alder"
COPPER = ROOT / "documents" / "packet_copper"
GOLDEN = ROOT / "golden"

EXPORTER = "KAVARA VALLEY EXPORTS LTD"
ALDER_NAME = "ALDER AND VINE IMPORTS, INC."
COPPER_NAME = "COPPERLINE PROVISIONS LLC"

INK = (28, 30, 36)
FAINT = (92, 96, 104)
ACCENT = (14, 92, 84)
RUST = (154, 52, 32)
STAMP_RED = (168, 38, 38)
STAMP_BLUE = (34, 64, 148)
HAND = (30, 52, 140)
PAPER = (253, 251, 245)

_FONT_DIRS = (
    "/usr/share/fonts/truetype/liberation",
    "/usr/share/fonts/truetype/dejavu",
    "/System/Library/Fonts",
)
_FONT_FILES = {
    "sans": ("LiberationSans-Regular.ttf", "DejaVuSans.ttf"),
    "sans_b": ("LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"),
    "sans_i": ("LiberationSans-Italic.ttf", "DejaVuSans.ttf"),
    "serif": ("LiberationSerif-Regular.ttf", "DejaVuSerif.ttf"),
    "serif_b": ("LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf"),
    "serif_i": ("LiberationSerif-Italic.ttf", "DejaVuSerif.ttf"),
    "mono": ("LiberationMono-Regular.ttf", "DejaVuSansMono.ttf"),
    "mono_b": ("LiberationMono-Bold.ttf", "DejaVuSansMono-Bold.ttf"),
}


def font(kind: str, size: int) -> ImageFont.ImageFont:
    for name in _FONT_FILES.get(kind, _FONT_FILES["sans"]):
        for directory in _FONT_DIRS:
            candidate = Path(directory) / name
            if candidate.exists():
                try:
                    return ImageFont.truetype(str(candidate), size)
                except OSError:
                    pass
    return ImageFont.load_default()


def text_w(draw: ImageDraw.ImageDraw, s: str, f: ImageFont.ImageFont) -> float:
    return draw.textlength(s, font=f)


def put(draw, xy, s, kind="sans", size=27, fill=INK, anchor="la"):
    draw.text(xy, s, fill=fill, font=font(kind, size), anchor=anchor)


def rule(draw, x0, x1, y, fill=(150, 152, 148), width=2):
    draw.line((x0, y, x1, y), fill=fill, width=width)


def logo(draw, x, y, scale=1.0, color=ACCENT):
    """Simple drawn mark: three arcs over a baseline, like terraced rows."""
    for i, r in enumerate((46, 34, 22)):
        box = (x + i * 12 * scale, y + (46 - r) * scale,
               x + (i * 12 + 2 * r) * scale, y + (46 + r) * scale)
        draw.arc(box, start=180, end=360, fill=color, width=max(2, int(5 * scale)))
    draw.line((x - 4 * scale, y + 48 * scale, x + 118 * scale, y + 48 * scale),
              fill=color, width=max(2, int(5 * scale)))


def signature(draw, x, y, scale=1.0, color=HAND, seed=7):
    """Ink scribble signature: overlapping bezier-ish strokes."""
    rng = random.Random(seed)
    pts = []
    for i in range(90):
        t = i / 89
        px = x + t * 230 * scale
        py = y + math.sin(t * 9.5 + seed) * 26 * scale * (1 - t * 0.35) \
            + math.sin(t * 23) * 7 * scale + rng.uniform(-2, 2)
        pts.append((px, py))
    draw.line(pts, fill=color, width=max(2, int(4 * scale)))
    pts2 = [(x + 30 * scale + i * 2.1 * scale,
             y + 34 * scale - i * 0.55 * scale + math.sin(i / 6) * 9 * scale)
            for i in range(70)]
    draw.line(pts2, fill=color, width=max(2, int(3 * scale)))


def hand_note(img, xy, s, size=34, angle=-4.0, color=HAND):
    """Handwritten annotation on a transparent layer, rotated."""
    layer = Image.new("RGBA", (900, 110), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.text((8, 18), s, fill=color + (235,), font=font("serif_i", size))
    layer = layer.rotate(angle, resample=Image.BICUBIC, expand=True)
    img.paste(layer, xy, layer)


def stamp(img, xy, lines, color=STAMP_RED, angle=-9.0, size=40):
    """Rubber stamp: double border, uneven ink, rotated, over the text."""
    w = int(max(len(s) for s in lines) * size * 0.72) + 70
    h = len(lines) * int(size * 1.25) + 44
    layer = Image.new("RGBA", (w + 30, h + 30), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle((8, 8, w + 18, h + 18), radius=16,
                        outline=color + (215,), width=6)
    d.rounded_rectangle((22, 22, w + 4, h + 4), radius=10,
                        outline=color + (150,), width=2)
    y = 30
    for s in lines:
        d.text(((w + 26) / 2, y), s, fill=color + (225,),
               font=font("sans_b", size), anchor="ma")
        y += int(size * 1.25)
    # uneven ink: erase speckles
    rng = random.Random(11)
    px = layer.load()
    for _ in range(2600):
        x, yy = rng.randrange(layer.width), rng.randrange(layer.height)
        if px[x, yy][3] > 0 and rng.random() < 0.55:
            px[x, yy] = (0, 0, 0, 0)
    layer = layer.rotate(angle, resample=Image.BICUBIC, expand=True)
    img.paste(layer, xy, layer)


def add_noise(img, amount=5200, seed=42, dark=True):
    rng = random.Random(seed)
    d = ImageDraw.Draw(img, "RGBA")
    for _ in range(amount):
        x, y = rng.randrange(img.width), rng.randrange(img.height)
        v = rng.randrange(70, 170) if dark else rng.randrange(180, 245)
        d.point((x, y), fill=(v, v, v, rng.randrange(40, 130)))
    return img


def bleed_through(img, lines, seed=5):
    """Faint mirrored text showing through from the back of the sheet."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    y = 300
    for s in lines:
        d.text((140, y), s, fill=(120, 122, 130, 46), font=font("serif", 27))
        y += 54
    layer = layer.transpose(Image.FLIP_LEFT_RIGHT).filter(ImageFilter.GaussianBlur(1.6))
    img.paste(layer, (0, 0), layer)
    return img


def fade_regions(img, seed=9):
    """Uneven scanner exposure: pale bands and a darker edge."""
    overlay = Image.new("L", img.size, 0)
    d = ImageDraw.Draw(overlay)
    d.rectangle((0, 0, img.width, 240), fill=52)
    d.rectangle((0, img.height - 420, img.width, img.height), fill=38)
    d.ellipse((-300, 500, 700, 1250), fill=44)
    overlay = overlay.filter(ImageFilter.GaussianBlur(90))
    white = Image.new("RGB", img.size, (255, 255, 252))
    return Image.composite(white, img, overlay)


def shadow_gradient(img, strength=0.34):
    """Diagonal light falloff, as from a phone photo near a window."""
    grad = Image.linear_gradient("L").resize((img.width * 2, img.height * 2))
    grad = grad.rotate(18, expand=False).crop(
        (img.width // 2, img.height // 2, img.width // 2 + img.width,
         img.height // 2 + img.height))
    grad = grad.filter(ImageFilter.GaussianBlur(60))
    grad = grad.point(lambda v: int(255 - strength * v))
    dark = ImageEnhance.Brightness(img).enhance(0.55)
    return Image.composite(img, dark, grad)


def perspective(img, inset=46):
    """Mild keystone so the page looks photographed, not scanned."""
    w, h = img.size
    coeffs = _find_coeffs(
        [(inset, 26), (w - inset - 14, 0), (w - 8, h - 30), (14, h - 6)],
        [(0, 0), (w, 0), (w, h), (0, h)],
    )
    return img.transform((w, h), Image.PERSPECTIVE, coeffs,
                         resample=Image.BICUBIC, fillcolor=(214, 208, 194))


def _find_coeffs(target, source):
    import numpy as np

    matrix = []
    for (x, y), (u, v) in zip(target, source, strict=True):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    a = np.array(matrix, dtype=float)
    b = np.array([c for point in source for c in point], dtype=float)
    return tuple(np.linalg.solve(a, b))


def new_page(width=1240, height=1754, paper=PAPER):
    img = Image.new("RGB", (width, height), paper)
    return img, ImageDraw.Draw(img)


def letterhead(draw, name, addr_lines, tax, color=ACCENT, title=None):
    logo(draw, 78, 58, 0.92, color)
    put(draw, (228, 52), name, "serif_b", 37, INK)
    y = 102
    for s in addr_lines:
        put(draw, (230, y), s, "sans", 23, FAINT)
        y += 31
    put(draw, (1162, 58), tax, "mono", 22, FAINT, anchor="ra")
    if title:
        put(draw, (1162, 96), title, "sans_b", 30, color, anchor="ra")
    rule(draw, 78, 1162, 196, fill=color, width=4)
    rule(draw, 78, 1162, 204, fill=(190, 190, 182), width=1)


def footer(draw, left, right="Page 1 of 1"):
    rule(draw, 78, 1162, 1668, fill=(190, 190, 182), width=1)
    put(draw, (78, 1682), left, "sans", 20, FAINT)
    put(draw, (1162, 1682), right, "sans", 20, FAINT, anchor="ra")


def table(draw, x, y, widths, rows, row_h=46, header=True, aligns=None,
          size=24, zebra=True):
    """Ruled table. Returns y below the table."""
    total_w = sum(widths)
    aligns = aligns or ["l"] * len(widths)
    for r, row in enumerate(rows):
        is_head = header and r == 0
        if is_head:
            draw.rectangle((x, y, x + total_w, y + row_h), fill=(232, 238, 235))
        elif zebra and r % 2 == 0:
            draw.rectangle((x, y, x + total_w, y + row_h), fill=(247, 246, 240))
        cx = x
        for c, cell in enumerate(row):
            kind = "sans_b" if is_head else "sans"
            if aligns[c] == "r":
                put(draw, (cx + widths[c] - 12, y + 9), str(cell), kind, size, INK, anchor="ra")
            elif aligns[c] == "c":
                put(draw, (cx + widths[c] / 2, y + 9), str(cell), kind, size, INK, anchor="ma")
            else:
                put(draw, (cx + 12, y + 9), str(cell), kind, size, INK)
            draw.line((cx, y, cx, y + row_h), fill=(178, 180, 172), width=1)
            cx += widths[c]
        draw.line((cx, y, cx, y + row_h), fill=(178, 180, 172), width=1)
        rule(draw, x, x + total_w, y, fill=(150, 152, 146), width=2 if is_head else 1)
        y += row_h
    rule(draw, x, x + total_w, y, fill=(150, 152, 146), width=2)
    return y


# ---------------------------------------------------------------------------
# Born-digital PDF writer: positioned text, several fonts, vector rules,
# a drawn stamp and signature. The text layer stays machine readable, so
# the deterministic engine extracts exactly what a reviewer sees.
# ---------------------------------------------------------------------------

class PdfPage:
    def __init__(self):
        self.ops: list[str] = []

    @staticmethod
    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def text(self, x, y, s, font_name="F1", size=10, color=(0.11, 0.12, 0.14)):
        r, g, b = color
        self.ops.append(
            f"BT {r:.2f} {g:.2f} {b:.2f} rg /{font_name} {size} Tf "
            f"{x:.1f} {y:.1f} Td ({self._esc(s)}) Tj ET"
        )

    def line(self, x0, y0, x1, y1, width=0.7, color=(0.62, 0.63, 0.60)):
        r, g, b = color
        self.ops.append(
            f"{r:.2f} {g:.2f} {b:.2f} RG {width} w {x0:.1f} {y0:.1f} m "
            f"{x1:.1f} {y1:.1f} l S"
        )

    def rect(self, x, y, w, h, width=0.8, color=(0.62, 0.63, 0.60), fill=None):
        if fill:
            r, g, b = fill
            self.ops.append(f"{r:.2f} {g:.2f} {b:.2f} rg {x:.1f} {y:.1f} {w:.1f} {h:.1f} re f")
        r, g, b = color
        self.ops.append(
            f"{r:.2f} {g:.2f} {b:.2f} RG {width} w {x:.1f} {y:.1f} {w:.1f} {h:.1f} re S"
        )

    def stamp(self, x, y, lines, angle=-9, color=(0.66, 0.15, 0.15)):
        rad = math.radians(angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        w = max(len(s) for s in lines) * 8.6 + 26
        h = len(lines) * 17 + 18
        r, g, b = color
        self.ops.append(
            f"q {cos_a:.3f} {sin_a:.3f} {-sin_a:.3f} {cos_a:.3f} {x:.1f} {y:.1f} cm "
            f"{r:.2f} {g:.2f} {b:.2f} RG 1.6 w 0 0 {w:.0f} {h:.0f} re S "
            f"0.7 w 4 4 {w - 8:.0f} {h - 8:.0f} re S"
        )
        ty = h - 22
        for s in lines:
            self.ops.append(
                f"BT {r:.2f} {g:.2f} {b:.2f} rg /F2 12 Tf "
                f"{(w - len(s) * 7.4) / 2:.1f} {ty:.1f} Td ({self._esc(s)}) Tj ET"
            )
            ty -= 17
        self.ops.append("Q")

    def signature(self, x, y, scale=1.0, seed=7):
        rng = random.Random(seed)
        pts = []
        for i in range(70):
            t = i / 69
            px = x + t * 118 * scale
            py = y + math.sin(t * 9.5 + seed) * 13 * scale * (1 - t * 0.35) \
                + math.sin(t * 23) * 3.5 * scale + rng.uniform(-1, 1)
            pts.append((px, py))
        path = " ".join(
            f"{px:.1f} {py:.1f} {'m' if i == 0 else 'l'}" for i, (px, py) in enumerate(pts)
        )
        self.ops.append(f"0.12 0.20 0.55 RG 1.3 w {path} S")

    def bytes(self) -> bytes:
        return "\n".join(self.ops).encode("latin-1", "replace")


def write_pdf(path: Path, page: PdfPage) -> None:
    body = page.bytes()
    fonts = {
        "F1": "Helvetica", "F2": "Helvetica-Bold", "F3": "Times-Roman",
        "F4": "Courier", "F5": "Times-Bold", "F6": "Helvetica-Oblique",
    }
    font_objs = []
    resources = []
    for i, (key, base) in enumerate(fonts.items(), start=5):
        font_objs.append(f"<< /Type /Font /Subtype /Type1 /BaseFont /{base} >>".encode())
        resources.append(f"/{key} {i} 0 R")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        ("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
         f"/Contents 4 0 R /Resources << /Font << {' '.join(resources)} >> >> >>").encode(),
        b"<< /Length " + str(len(body)).encode() + b" >>\nstream\n" + body + b"\nendstream",
        *font_objs,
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
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    path.write_bytes(bytes(out))


def write_image_pdf(path: Path, images: list[Image.Image]) -> None:
    buf = io.BytesIO()
    images[0].save(buf, format="PDF", save_all=True,
                   append_images=images[1:], resolution=150)
    path.write_bytes(buf.getvalue())


TEAL = (0.05, 0.36, 0.33)
GREY = (0.36, 0.38, 0.41)
DARK = (0.11, 0.12, 0.14)


def digital_invoice(*, number, date, consignee, consignee_addr, po, goods,
                    packages, net, gross, total, total_words, container, seal,
                    discharge, vessel, voyage, shipped, eta, equiv_note,
                    stamp_lines, seed) -> PdfPage:
    """Dense born-digital commercial invoice. Labelled lines the offline
    engine reads are kept verbatim; everything else is substance."""
    p = PdfPage()
    # letterhead
    for i, r in enumerate((24, 17, 10)):
        cx, cy = 66, 786
        p.ops.append(
            f"{TEAL[0]} {TEAL[1]} {TEAL[2]} RG 1.8 w {cx - r} {cy} m "
            f"{cx - r} {cy + r} {cx + r} {cy + r} {cx + r} {cy} c S")
    p.line(38, 786, 96, 786, 1.8, TEAL)
    p.text(112, 798, EXPORTER, "F5", 15)
    p.text(112, 784, "14 Terraced Row, Kavara Free Zone, Kavara Port  TN-4021", "F1", 8.5, GREY)
    p.text(112, 773, "exports@kavaravalley.example  +216 70 000 114", "F1", 8.5, GREY)
    p.text(452, 800, "Tax ID: TN-8841207-K", "F4", 8.5, GREY)
    p.text(452, 788, "COMMERCIAL INVOICE", "F2", 12.5, TEAL)
    p.line(40, 762, 555, 762, 2.2, TEAL)
    p.line(40, 759, 555, 759, 0.6)

    # meta box
    p.rect(352, 690, 203, 60, fill=(0.96, 0.97, 0.96))
    meta = [
        f"Invoice No: {number}",
        f"Date: {date}",
        f"Buyer PO: {po}",
        "Payment: Net 45 days, TT",
    ]
    y = 736
    for s in meta:
        p.text(362, y, s, "F4" if "No:" in s else "F1", 9)
        y -= 13.5

    # parties
    p.text(40, 742, "Seller", "F2", 9, TEAL)
    p.text(40, 729, f"Exporter: {EXPORTER}", "F1", 9.5)
    p.text(40, 717, "14 Terraced Row, Kavara Free Zone", "F1", 9, GREY)
    p.text(40, 706, "Kavara Port TN-4021, Tunisia (TN)", "F1", 9, GREY)
    p.text(40, 694, "VAT TN-8841207-K  EORI TN8841207", "F4", 8, GREY)

    p.text(40, 672, "Buyer", "F2", 9, TEAL)
    p.text(40, 659, f"Consignee: {consignee}", "F1", 9.5)
    p.text(40, 647, consignee_addr[0], "F1", 9, GREY)
    p.text(40, 636, consignee_addr[1], "F1", 9, GREY)
    p.text(352, 672, "Notify party: same as consignee", "F6", 9, GREY)
    p.text(352, 659, "Marks: KAV / order no. on each carton", "F1", 8.5, GREY)
    p.text(352, 647, "Packing: export cartons, palletised", "F1", 8.5, GREY)
    p.text(352, 636, "Insurance: seller, ICC (A) 110%", "F1", 8.5, GREY)

    # shipment strip
    p.rect(40, 576, 515, 46)
    ship = [
        "Incoterms: CFR",
        "Currency: USD",
        "Port of Loading: Kavara Port",
        f"Port of Discharge: {discharge}",
        "Country of Origin: TN",
        f"Vessel: {vessel}  Voyage {voyage}",
        f"Shipped on board: {shipped}   ETA: {eta}",
        f"Container: {container}   Seal: {seal}   FCL 40ft HC",
    ]
    positions = [(48, 608), (150, 608), (248, 608), (410, 608),
                 (48, 594), (150, 594), (330, 594), (48, 581)]
    for s, (x, y) in zip(ship, positions, strict=True):
        p.text(x, y, s, "F1", 8.6)

    # goods table
    p.text(40, 556, "Goods", "F2", 10, TEAL)
    p.rect(40, 520, 515, 26, fill=(0.92, 0.94, 0.93))
    p.text(46, 529, "Ref | Description | Cartons | Pieces | Unit | Line total | Net | Gross",
           "F2", 8.2)
    y = 500
    for line, detail in goods:
        p.text(44, y, line, "F4", 6.8)
        p.text(58, y - 12, detail, "F6", 8, GREY)
        p.line(40, y - 19, 555, y - 19, 0.5)
        y -= 34
    p.rect(40, y + 2, 515, 546 - y - 2, width=0.9)

    # totals box
    ty = y - 8
    p.rect(330, ty - 78, 225, 84, fill=(0.97, 0.97, 0.95))
    p.text(340, ty - 14, f"Total Packages: {packages:,}", "F1", 9.5)
    p.text(340, ty - 28, f"Net Weight: {net:,.0f} KG", "F1", 9.5)
    p.text(340, ty - 42, f"Gross Weight: {gross:,.0f} KG", "F1", 9.5)
    p.line(340, ty - 50, 545, ty - 50, 0.7)
    p.text(340, ty - 66, f"Total Amount: {total:,.2f}", "F2", 11)
    p.text(40, ty - 14, "Amount in words:", "F2", 9, TEAL)
    p.text(40, ty - 28, total_words, "F3", 9.5)
    p.text(40, ty - 44, equiv_note, "F6", 8.4, GREY)
    p.text(40, ty - 58, "CFR value includes freight and marine insurance.", "F6", 8.4, GREY)
    p.text(40, ty - 72, "Shortage claims within 14 days of discharge.", "F6", 8.4, GREY)

    # bank and declaration
    by = ty - 108
    p.text(40, by, "Remit to: Kavara Valley Exports Ltd, Banque du Littoral, Kavara Port", "F1", 8.6)
    p.text(40, by - 13, "IBAN TN59 1000 4021 8841 2070 0114   SWIFT BLITTNTT   Ref: invoice no.", "F4", 8.2, GREY)
    p.text(40, by - 32, "We declare the goods above are of TN origin and the prices are true and correct.", "F3", 9)
    ey = by - 58
    p.text(40, ey, "Documents enclosed with this invoice", "F2", 9, TEAL)
    enclosed = [
        "[x] Packing list (detail and forwarder summary sheets)",
        "[x] Bill of lading, 3 originals, clean on board",
        "[x] Certificate of origin, chamber stamped",
        "[x] Certificate of analysis, lots as listed above",
        "[ ] Phytosanitary certificate, to follow by courier",
    ]
    for i, item in enumerate(enclosed):
        p.text(48, ey - 15 - i * 13, item, "F1", 8.6, GREY)
    p.text(330, ey, "Terms", "F2", 9, TEAL)
    terms = [
        "Title passes on payment in full. Risk passes",
        "on loading at Kavara Port. Late payment at",
        "1.0% per month. Claims for shortage or damage",
        "within 14 days of discharge, with survey report.",
        "This invoice is issued under CFR Incoterms 2020.",
    ]
    for i, item in enumerate(terms):
        p.text(330, ey - 15 - i * 13, item, "F1", 8.6, GREY)
    p.signature(392, by - 168, 1.0, seed)
    p.text(392, by - 188, "A. Mansour, Export Manager", "F1", 8.6, GREY)
    p.line(388, by - 176, 540, by - 176, 0.6)
    p.stamp(58, by - 196, stamp_lines, angle=-8)
    p.line(40, 44, 555, 44, 0.6)
    p.text(40, 32, f"{EXPORTER}  Doc control INV-F-04 rev 6", "F1", 7.6, GREY)
    p.text(500, 32, "Page 1 of 1", "F1", 7.6, GREY)
    return p


D01_GOODS = [
    ("KV-OL-2L | Olive oil 2L tins | 1,200 CTN | 1,200 PCS | unit 13.75 | "
     "total 16,500.00 | net 6,000 KG | gross 6,300 KG",
     "HS 1509.10  Lot LOT-2027-0117-A  harvest 2026/27  expiry 2028-06  24 pallets"),
    ("KV-DT-500 | Pitted dates 500g boxes | 900 CTN | 10,800 PCS | unit 3.20 | "
     "total 34,560.00 | net 10,800 KG | gross 11,700 KG",
     "HS 0804.10  Lot LOT-2027-0117-B  crop 2026  expiry 2027-12  18 pallets"),
]
E01_GOODS = [
    ("KV-OL-2L | Olive oil 2L tins | 1,400 CTN | 1,400 PCS | unit 14.90 | "
     "total 20,860.00 | net 7,000 KG | gross 7,630 KG",
     "HS 1509.10  Lot LOT-2027-0130-A  harvest 2026/27  expiry 2028-06  28 pallets"),
    ("KV-DT-500 | Pitted dates 500g boxes | 300 CTN | 3,600 PCS | unit 3.43 | "
     "total 12,360.00 | net 3,600 KG | gross 3,870 KG",
     "HS 0804.10  Lot LOT-2027-0130-B  crop 2026  expiry 2027-12  6 pallets"),
]


# ---------------------------------------------------------------------------
# Rendered documents: photo, scans, certificates, separator page.
# ---------------------------------------------------------------------------

def invoice_photo() -> Image.Image:
    """D-02: EUR invoice photographed at an angle, stamped, corrected by hand."""
    img, d = new_page()
    letterhead(d, EXPORTER,
               ["14 Terraced Row, Kavara Free Zone", "Kavara Port TN-4021"],
               "Tax ID: TN-8841207-K", title="COMMERCIAL INVOICE")
    put(d, (78, 228), "Invoice No: KAV-INV-2027-0121", "mono_b", 29)
    put(d, (700, 228), "Date: 21/01/2027", "sans", 27)
    put(d, (78, 272), f"Exporter: {EXPORTER}", "sans", 27)
    put(d, (78, 308), f"Consignee: {ALDER_NAME}", "sans", 27)
    put(d, (78, 344), "88 Alder Street, Bayonne NJ 07002, USA", "sans", 24, FAINT)
    put(d, (78, 384), "Buyer PO: AV-2027-0091    Incoterms: CFR Northgate    Currency: EUR",
        "sans", 25)
    put(d, (78, 420), "Vessel: MV Kavara Star  Voyage 114N    Container: TRLU8841201",
        "sans", 25)
    y = table(d, 78, 478, [170, 330, 150, 170, 264], [
        ["Ref", "Description", "Cartons", "Unit EUR", "Line total EUR"],
        ["KV-OL-2L", "Olive oil 2L tins", "1,000", "12.70", "12,700.00"],
        ["", "HS 1509.10  Lot LOT-2027-0121-C", "", "", ""],
    ], row_h=52, aligns=["l", "l", "r", "r", "r"], size=26)
    # handwritten quantity correction over the printed 1,000
    d.line((596, 566, 716, 552), fill=HAND, width=5)
    hand_note(img, (610, 486), "980 loaded?", size=40, angle=-6)
    put(d, (78, y + 26), "Total Packages: 1,000 CTN", "sans", 28)
    put(d, (78, y + 70), "Net Weight: 5,000 KG    (11,023 lb)", "sans", 28)
    put(d, (78, y + 114), "Gross Weight: 5,450 KG    (12,015 lb)", "sans", 28)
    put(d, (78, y + 168), "Total Amount: EUR 12,700.00", "sans_b", 32)
    put(d, (78, y + 218), "Amount in words: twelve thousand seven hundred euro", "serif_i", 26, FAINT)
    put(d, (78, y + 268), "Payment: Net 45 days by TT.  Bank: Banque du Littoral, Kavara Port.", "sans", 24)
    put(d, (78, y + 304), "IBAN TN59 1000 4021 8841 2070 0114   SWIFT BLITTNTT", "mono", 23, FAINT)
    put(d, (78, y + 356), "Note: second invoice for the same container, issued after the", "sans", 24, FAINT)
    put(d, (78, y + 390), "bill of lading was cut. Confirm quantities with the warehouse.", "sans", 24, FAINT)
    signature(d, 760, y + 470, 1.25, seed=21)
    put(d, (760, y + 540), "A. Mansour, Export Manager", "sans", 23, FAINT)
    footer(d, "Kavara Valley Exports Ltd  Doc control INV-F-04 rev 6")
    stamp(img, (612, y + 120), ["RECEIVED", "22 JAN 2027"], STAMP_RED, angle=-10, size=42)
    hand_note(img, (96, y + 452), "copy to broker - check ctns", size=36, angle=-3)
    img = shadow_gradient(img, 0.30)
    img = perspective(img, inset=52)
    img = add_noise(img, 3800, seed=31)
    img = img.rotate(3.2, resample=Image.BICUBIC, expand=True,
                     fillcolor=(206, 198, 182))
    return img.filter(ImageFilter.GaussianBlur(0.55))


def bill_of_lading() -> Image.Image:
    """D-04: scanned bill of lading, faded, ON BOARD stamp over the table."""
    img, d = new_page(paper=(250, 248, 240))
    put(d, (78, 64), "TRANSRAIL OCEAN LINES", "serif_b", 40, (24, 44, 92))
    put(d, (78, 116), "Ocean Bill of Lading  -  negotiable, three originals", "sans_i", 25, FAINT)
    put(d, (1162, 64), "MBL No: TRLV8841207", "mono_b", 29, INK, anchor="ra")
    put(d, (1162, 104), "Date: 19 Jan 2027", "sans", 26, INK, anchor="ra")
    rule(d, 78, 1162, 162, fill=(24, 44, 92), width=5)
    rows = [
        ("Shipper / Exporter", f"{EXPORTER}\n14 Terraced Row, Kavara Free Zone, Kavara Port TN-4021"),
        ("Consignee", f"{ALDER_NAME}\n88 Alder Street, Bayonne NJ 07002, USA"),
        ("Notify party", "Alder and Vine Imports, Inc.  Attn: inbound desk  +1 201 555 0114"),
        ("Carrier", "Transrail Ocean Lines"),
        ("Vessel / Voyage", "MV Kavara Star  /  114N"),
        ("Port of Loading", "Kavara Port (TNKVP)"),
        ("Port of Discharge", "Northgate Terminal (USNGT)"),
        ("Place of delivery", "Bayonne, NJ  -  CY to CY"),
        ("Freight", "Freight prepaid  -  CFR Northgate  -  14 days demurrage free time"),
    ]
    y = 196
    for label, value in rows:
        put(d, (78, y), label, "sans_b", 24, (24, 44, 92))
        for i, part in enumerate(value.split("\n")):
            put(d, (430, y + i * 34), part, "sans", 25)
        y += 76 if "\n" in value else 50
        rule(d, 78, 1162, y - 12, fill=(196, 198, 190), width=1)
    y = table(d, 78, y + 8, [250, 190, 150, 244, 250], [
        ["Container", "Seal", "Packages", "Description", "Gross weight"],
        ["TRLU8841201", "SL884120", "3,100 CTN", "Olive oil, dates,\nalmonds, as invoiced", "23,450 KG"],
        ["40ft HC, FCL", "shipper load", "said to contain", "HS 1509 / 0804 / 0802", "(51,699 lb)"],
    ], row_h=64, aligns=["l", "l", "r", "l", "r"], size=25)
    put(d, (78, y + 24), "Total Packages: 3,100 CTN (three thousand one hundred cartons)", "sans", 26)
    put(d, (78, y + 66), "Gross Weight: 23,450 KG  -  shipper's load, stow and count", "sans", 26)
    put(d, (78, y + 116), "Shipped on board 19/01/2027 at Kavara Port.  Clean on board.", "serif_i", 26, FAINT)
    put(d, (78, y + 158), "Terms: carrier liability limited per COGSA.  General average per York-Antwerp 2016.", "sans", 22, FAINT)
    put(d, (78, y + 192), "Original 1 of 3.  Surrender one original duly endorsed for delivery.", "sans", 22, FAINT)
    clauses = [
        "1. The carrier is not responsible for the weight, contents or condition of",
        "    shipper-loaded containers. Seal integrity was checked at gate-in.",
        "2. Freight prepaid includes terminal handling at load port only. Destination",
        "    charges, customs duties and taxes are for the consignee's account.",
        "3. Demurrage and detention per tariff TRL-US-2027, free time as stated above.",
        "4. Notify party is named for information only and is not a party to this contract.",
    ]
    cy = y + 248
    for clause in clauses:
        put(d, (78, cy), clause, "sans", 21, FAINT)
        cy += 32
    signature(d, 800, cy + 56, 1.2, seed=33)
    put(d, (800, cy + 124), "For the carrier, Kavara Port agency", "sans", 22, FAINT)
    footer(d, "Transrail Ocean Lines  Form TRL-BL-11")
    stamp(img, (640, y - 66), ["ON BOARD", "19 JAN 2027"], STAMP_BLUE, angle=-7, size=40)
    hand_note(img, (110, cy + 70), "orig. to bank 20/01", size=34, angle=-2)
    img = bleed_through(img, ["...freight prepaid...", "...said to contain...",
                              "...notify party..."], seed=6)
    img = fade_regions(img)
    img = add_noise(img, 6400, seed=17)
    img = img.rotate(1.4, resample=Image.BICUBIC, expand=True,
                     fillcolor=(228, 224, 212))
    return img.filter(ImageFilter.GaussianBlur(0.7))


def certificate_origin() -> Image.Image:
    img, d = new_page(paper=(252, 250, 242))
    d.rectangle((52, 52, 1188, 1702), outline=ACCENT, width=4)
    d.rectangle((66, 66, 1174, 1688), outline=(170, 178, 168), width=1)
    logo(d, 540, 104, 1.15, ACCENT)
    put(d, (620, 232), "CERTIFICATE OF ORIGIN", "serif_b", 44, INK, anchor="ma")
    put(d, (620, 292), "Chamber of Commerce, Kavara Port", "serif_i", 27, FAINT, anchor="ma")
    put(d, (110, 362), "Document No: COO-2027-0417", "mono_b", 27)
    put(d, (1130, 362), "Date: 18/01/2027", "sans", 26, INK, anchor="ra")
    put(d, (110, 430), f"Exporter: {EXPORTER}", "sans", 27)
    put(d, (110, 470), "14 Terraced Row, Kavara Free Zone, Kavara Port TN-4021", "sans", 24, FAINT)
    put(d, (110, 528), f"Consignee: {ALDER_NAME}", "sans", 27)
    put(d, (110, 568), "88 Alder Street, Bayonne NJ 07002, USA", "sans", 24, FAINT)
    put(d, (110, 626), "Country of Origin: TN (Tunisia)", "sans_b", 28)
    put(d, (110, 674), "Means of transport: MV Kavara Star 114N, container TRLU8841201", "sans", 25)
    y = table(d, 110, 736, [190, 430, 200, 200], [
        ["Ref", "Description of goods", "Quantity", "Gross KG"],
        ["KV-OL-2L", "Olive oil 2L tins, HS 1509.10", "2,200 CTN", "11,750"],
        ["KV-DT-500", "Pitted dates 500g boxes, HS 0804.10", "900 CTN", "11,700"],
        ["", "Total as declared by exporter", "3,100 CTN", "23,450"],
    ], row_h=54, aligns=["l", "l", "r", "r"], size=25)
    put(d, (110, y + 30), "The undersigned certifies that the goods described above originate in", "serif", 26)
    put(d, (110, y + 68), "Tunisia and were produced by Kavara Valley Exports Ltd, Kavara Port.", "serif", 26)
    put(d, (110, y + 124), "Invoice refs: KAV-INV-2027-0117, KAV-INV-2027-0121", "mono", 23, FAINT)
    # round chamber seal
    cx, cy, r = 920, y + 300, 118
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=STAMP_BLUE, width=5)
    d.ellipse((cx - r + 16, cy - r + 16, cx + r - 16, cy + r - 16),
              outline=STAMP_BLUE, width=2)
    put(d, (cx, cy - 44), "CHAMBER OF", "sans_b", 27, STAMP_BLUE, anchor="ma")
    put(d, (cx, cy - 8), "COMMERCE", "sans_b", 27, STAMP_BLUE, anchor="ma")
    put(d, (cx, cy + 30), "KAVARA PORT", "sans_b", 24, STAMP_BLUE, anchor="ma")
    signature(d, 150, y + 300, 1.3, seed=44)
    put(d, (150, y + 368), "Authorised signatory", "sans", 23, FAINT)
    put(d, (110, 1618), "Certificate of origin  Form COO-2", "sans", 20, FAINT)
    put(d, (1130, 1618), "Original", "sans", 20, FAINT, anchor="ra")
    img = fade_regions(img)
    img = add_noise(img, 4200, seed=23)
    return img.rotate(0.8, resample=Image.BICUBIC, expand=True,
                      fillcolor=(230, 226, 214)).filter(ImageFilter.GaussianBlur(0.6))


def certificate_analysis() -> Image.Image:
    img, d = new_page(paper=(251, 250, 246))
    letterhead(d, "KAVARA AGRI LABS",
               ["Zone Industrielle Lot 9, Kavara Port", "accredited ISO/IEC 17025"],
               "Report COA-2027-0418", title="CERTIFICATE OF ANALYSIS",
               color=(96, 64, 128))
    put(d, (78, 228), "Document No: COA-2027-0418", "mono_b", 28)
    put(d, (1162, 228), "Date: 18 Jan 2027", "sans", 26, INK, anchor="ra")
    put(d, (78, 270), f"Client: {EXPORTER}", "sans", 26)
    put(d, (78, 306), "Sampled: 15/01/2027   Received: 16/01/2027   Method: in-house SOP-QC-14",
        "sans", 24, FAINT)
    y = table(d, 78, 366, [250, 210, 300, 160, 164], [
        ["Lot / Ref", "Parameter", "Result", "Limit", "Verdict"],
        ["LOT-2027-0117-A", "Acidity (oleic)", "0.4 %", "max 0.8 %", "PASS"],
        ["KV-OL-2L", "Peroxide value", "9.1 meq/kg", "max 20", "PASS"],
        ["", "Moisture and volatiles", "0.12 %", "max 0.2 %", "PASS"],
        ["LOT-2027-0117-B", "Moisture", "18 %", "max 20 %", "PASS"],
        ["KV-DT-500", "Foreign matter", "0.03 %", "max 0.5 %", "PASS"],
        ["", "Aflatoxin B1", "< 2 ug/kg", "max 5", "PASS"],
        ["LOT-2027-0121-C", "Acidity (oleic)", "0.5 %", "max 0.8 %", "PASS"],
        ["KV-OL-2L", "Sensory panel", "no defect", "-", "PASS"],
    ], row_h=50, aligns=["l", "l", "r", "r", "c"], size=24)
    put(d, (78, y + 26), "Samples drawn from sealed cartons at the export warehouse, seal SL884120 intact.", "sans", 24)
    put(d, (78, y + 64), "Results relate only to the samples tested. Retention samples held 90 days.", "sans", 24, FAINT)
    put(d, (78, y + 102), "Uncertainty of measurement available on request. Report issued without correction.", "sans", 23, FAINT)
    signature(d, 790, y + 196, 1.2, seed=55)
    put(d, (790, y + 262), "Dr L. Ben Ammar, Lab Director", "sans", 23, FAINT)
    footer(d, "Kavara Agri Labs  Report COA-2027-0418", right="Page 1 of 1")
    stamp(img, (120, y + 150), ["LAB COPY"], (96, 64, 128), angle=6, size=38)
    hand_note(img, (150, y + 330), "file with COO", size=34, angle=-3)
    img = bleed_through(img, ["...acidity...", "...moisture...", "...pass..."], seed=8)
    img = fade_regions(img)
    img = add_noise(img, 5600, seed=29)
    return img.rotate(-1.1, resample=Image.BICUBIC, expand=True,
                      fillcolor=(229, 226, 216)).filter(ImageFilter.GaussianBlur(0.7))


def separator_page() -> Image.Image:
    """Non-document page inside the forwarder bundle: intake must flag it."""
    img, d = new_page(paper=(246, 244, 238))
    put(d, (620, 420), "FORWARDER BUNDLE", "sans_b", 54, (120, 122, 118), anchor="ma")
    put(d, (620, 500), "separator sheet - not a trade document", "serif_i", 34, FAINT, anchor="ma")
    rule(d, 320, 920, 580, fill=(170, 170, 162), width=3)
    put(d, (620, 626), "Bundle ref FWD-8841  -  scanned at Kavara Port office", "sans", 27, FAINT, anchor="ma")
    put(d, (620, 676), "Contents: certificate of origin, certificate of analysis", "sans", 27, FAINT, anchor="ma")
    put(d, (620, 726), "This sheet was left in the scanner tray. Ignore.", "sans", 27, FAINT, anchor="ma")
    hand_note(img, (330, 860), "who keeps scanning this?", size=40, angle=-5)
    img = fade_regions(img)
    img = add_noise(img, 7000, seed=37)
    return img.rotate(0.5, resample=Image.BICUBIC, expand=True,
                      fillcolor=(226, 222, 210)).filter(ImageFilter.GaussianBlur(0.8))


def packing_scan() -> Image.Image:
    """E-02: skewed, faded packing list with lb equivalents and a tick-off."""
    img, d = new_page()
    letterhead(d, EXPORTER,
               ["14 Terraced Row, Kavara Free Zone", "Kavara Port TN-4021"],
               "Tax ID: TN-8841207-K", title="PACKING LIST")
    put(d, (78, 228), "Packing List No: KAV-PL-2027-0130", "mono_b", 29)
    put(d, (900, 228), "Date: 30/01/2027", "sans", 27)
    put(d, (78, 272), f"Exporter: {EXPORTER}", "sans", 27)
    put(d, (78, 308), f"Consignee: {COPPER_NAME}", "sans", 27)
    put(d, (78, 344), "412 Copperline Way, Houston TX 77032, USA", "sans", 24, FAINT)
    put(d, (78, 384), "Invoice ref: KAV-INV-2027-0130    Container: TRLU8841217  Seal: SL884131",
        "sans", 25)
    put(d, (78, 420), "Vessel: MV Kavara Star 115S    Port of Discharge: Copperline Dock", "sans", 25)
    y = table(d, 78, 478, [170, 320, 130, 150, 160, 154], [
        ["Ref", "Description", "Cartons", "Pieces", "Net KG", "Gross KG"],
        ["KV-OL-2L", "Olive oil 2L tins", "1,400", "1,400", "7,000", "7,630"],
        ["", "HS 1509.10  28 pallets", "", "", "", ""],
        ["KV-DT-500", "Pitted dates 500g", "300", "3,600", "3,600", "3,870"],
        ["", "HS 0804.10  6 pallets", "", "", "", ""],
    ], row_h=52, aligns=["l", "l", "r", "r", "r", "r"], size=26)
    # warehouse tick marks against each line
    for ty in (548, 652):
        d.line((1120, ty, 1142, ty + 26), fill=HAND, width=6)
        d.line((1142, ty + 26, 1180, ty - 22), fill=HAND, width=6)
    put(d, (78, y + 28), "Total Packages: 1,700 CTN", "sans_b", 29)
    put(d, (78, y + 76), "Net Weight: 10,600 KG    (23,369 lb)", "sans", 28)
    put(d, (78, y + 124), "Gross Weight: 11,500 KG    (25,353 lb)", "sans", 28)
    put(d, (78, y + 182), "Pallets: 34, heat treated, ISPM 15 stamped. Cartons shrink wrapped.", "sans", 24, FAINT)
    put(d, (78, y + 220), "Marks: CPL / KAV-INV-2027-0130 / Houston.  Keep dry, this side up.", "sans", 24, FAINT)
    put(d, (78, y + 258), "Checked against invoice KAV-INV-2027-0130. No shortage at loading.", "sans", 24, FAINT)
    handling = [
        "Handling: forklift from the marked side only. Do not stack above 3 pallets.",
        "Storage: cool and dry, away from direct sun. Dates are odour sensitive.",
        "Carton print: ref, lot, net and gross on two opposite faces, plus order no.",
        "Pallet wrap: clear film, corner boards on olive oil pallets only.",
        "Warehouse check: two counts agreed, seal SL884131 photographed at gate-out.",
    ]
    hy = y + 330
    for note in handling:
        put(d, (78, hy), note, "sans", 23, FAINT)
        hy += 38
    signature(d, 780, hy + 66, 1.25, seed=66)
    put(d, (780, hy + 136), "Warehouse lead, Kavara Port", "sans", 23, FAINT)
    footer(d, "Kavara Valley Exports Ltd  Doc control PL-F-02 rev 3")
    stamp(img, (110, hy + 46), ["CHECKED", "30 JAN 2027"], STAMP_BLUE, angle=5, size=38)
    hand_note(img, (470, hy + 196), "34 pallets counted twice", size=36, angle=-3)
    img = bleed_through(img, ["...packing list...", "...gross weight...",
                              "...keep dry..."], seed=12)
    img = fade_regions(img)
    img = add_noise(img, 6800, seed=41)
    img = img.rotate(2.1, resample=Image.BICUBIC, expand=True,
                     fillcolor=(224, 220, 208))
    return img.filter(ImageFilter.GaussianBlur(0.65))


# ---------------------------------------------------------------------------
# Packing list workbook: formatted detail sheet, forwarder summary sheet
# with a subtle conflict, mixed units and currencies in the notes.
# Core cell positions stay stable: document number B2, goods rows 8-10,
# totals row 12, so Sheet!Cell provenance in tests and the demo holds.
# ---------------------------------------------------------------------------

def write_xlsx(path: Path) -> None:
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "PACKING LIST"
    thin = Side(style="thin", color="B4B6AE")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    head_fill = PatternFill("solid", fgColor="E4ECE8")
    title_font = Font(name="Calibri", size=16, bold=True, color="0E5C54")
    bold = Font(name="Calibri", size=11, bold=True)
    normal = Font(name="Calibri", size=11)
    small = Font(name="Calibri", size=10, italic=True, color="5C6068")
    money = '#,##0.00'
    whole = '#,##0'

    widths = [18, 30, 14, 14, 16, 16, 30]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w

    ws.merge_cells("A1:G1")
    ws["A1"] = "PACKING LIST  -  Kavara Valley Exports Ltd"
    ws["A1"].font = title_font
    meta = [
        ("Packing List No:", "KAV-PL-2027-0117"),
        ("Date:", "2027-01-17"),
        ("Exporter:", EXPORTER),
        ("Consignee:", ALDER_NAME),
        ("Invoice ref:", "KAV-INV-2027-0117 and KAV-INV-2027-0121 (EUR), "
         "container TRLU8841201 seal SL884120"),
    ]
    for i, (label, value) in enumerate(meta, start=2):
        ws.cell(row=i, column=1, value=label).font = bold
        ws.merge_cells(start_row=i, start_column=2, end_row=i, end_column=7)
        c = ws.cell(row=i, column=2, value=value)
        c.font = normal

    header = ["Reference", "Description", "Cartons", "Pieces", "Net KG", "Gross KG", "Notes"]
    for c, value in enumerate(header, start=1):
        cell = ws.cell(row=7, column=c, value=value)
        cell.font = bold
        cell.fill = head_fill
        cell.border = border
        cell.alignment = Alignment(horizontal="center")
    goods = [
        ["KV-OL-2L", "Olive oil 2L tins", 1200, 1200, 6000, 6300,
         "HS 1509.10, 24 pallets, lot A"],
        ["KV-DT-500", "Pitted dates 500g boxes", 900, 10800, 10800, 11700,
         "HS 0804.10, 18 pallets, lot B"],
        ["KV-AL-10K", "Almonds 10kg sacks", 100, 100, 1000, 1040,
         "HS 0802.12, 2 pallets, not on D-01"],
    ]
    for r, row in enumerate(goods, start=8):
        for c, value in enumerate(row, start=1):
            cell = ws.cell(row=r, column=c, value=value)
            cell.font = normal
            cell.border = border
            if c >= 3 and isinstance(value, (int, float)):
                cell.number_format = whole
                cell.alignment = Alignment(horizontal="right")
    ws.cell(row=11, column=1, value="").border = border
    totals = ["TOTAL", "", "=SUM(C8:C10)", "=SUM(D8:D10)", "=SUM(E8:E10)", "=SUM(F8:F10)",
              "detail sheet, warehouse count"]
    for c, value in enumerate(totals, start=1):
        cell = ws.cell(row=12, column=c, value=value)
        cell.font = bold
        cell.border = border
        if c >= 3 and c <= 6:
            cell.number_format = whole
            cell.alignment = Alignment(horizontal="right")
    labels = [("Total Packages:", 2200), ("Net Weight (KG):", 17800),
              ("Gross Weight (KG):", 19040)]
    for i, (label, value) in enumerate(labels, start=13):
        ws.cell(row=i, column=1, value=label).font = bold
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=2)
        c = ws.cell(row=i, column=3, value=value)
        c.font = bold
        c.number_format = whole
    notes = [
        "Weights checked on the warehouse scale, 17/01/2027. Gross includes pallets.",
        "Equivalent weights for the US broker: net 39,242 lb, gross 41,976 lb.",
        "Almonds (KV-AL-10K) travel on this packing list but are not on invoice",
        "KAV-INV-2027-0117. They are covered by a separate proforma, ref PF-0117.",
        "Second invoice KAV-INV-2027-0121 is in EUR 12,700.00. At the fixed rate",
        "1.085 that is USD 13,779.50. Do not add it to the USD invoice value twice.",
        "Marks: KAV / order no. on each carton. Keep dry. This side up.",
    ]
    for i, note in enumerate(notes, start=17):
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=7)
        ws.cell(row=i, column=1, value=note).font = small
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_title_rows = "1:7"

    summary = wb.create_sheet("SUMMARY")
    for i, w in enumerate([18, 14, 16, 16, 34], start=1):
        summary.column_dimensions[get_column_letter(i)].width = w
    summary.merge_cells("A1:E1")
    summary["A1"] = "Summary (forwarder copy, retyped 18/01/2027)"
    summary["A1"].font = Font(name="Calibri", size=13, bold=True, color="5C6068")
    head = ["Reference", "Cartons", "Net KG", "Gross KG", "Forwarder note"]
    for c, value in enumerate(head, start=1):
        cell = summary.cell(row=2, column=c, value=value)
        cell.font = bold
        cell.fill = PatternFill("solid", fgColor="EFEDE6")
        cell.border = border
    rows = [
        ["KV-OL-2L", 1200, 6000, 6300, "as detail"],
        ["KV-DT-500", 900, 10800, 11700, "as detail"],
        ["KV-AL-10K", 100, 600, 640, "net per sack read as 6 kg"],
        ["TOTAL", 2200, 17400, 18640, "retyped, check against detail"],
    ]
    for r, row in enumerate(rows, start=3):
        for c, value in enumerate(row, start=1):
            cell = summary.cell(row=r, column=c, value=value)
            cell.font = bold if r == 6 else normal
            cell.border = border
            if isinstance(value, (int, float)):
                cell.number_format = whole
                cell.alignment = Alignment(horizontal="right")
    extra = [
        "Broker copy in lb: net 38,361 lb, gross 41,094 lb (from this sheet).",
        "EUR invoice value for customs entry: EUR 12,700.00 = USD 13,779.50.",
        "If this sheet disagrees with PACKING LIST, the detail sheet wins.",
    ]
    for i, note in enumerate(extra, start=8):
        summary.merge_cells(start_row=i, start_column=1, end_row=i, end_column=5)
        summary.cell(row=i, column=1, value=note).font = small
    wb.save(path)


def golden_invoice(file, number, date, consignee, goods, packages, net,
                   gross, total) -> dict:
    return {
        "file": file, "pages": [1], "document_type": "commercial_invoice",
        "document_number": number, "document_date": date,
        "exporter": {"name": EXPORTER, "address": None, "country": None},
        "consignee": {"name": consignee, "address": None, "country": None},
        "incoterms": "CFR", "currency": "USD", "total_amount": total,
        "total_packages": packages, "net_weight": net, "gross_weight": gross,
        "weight_unit": "KG", "goods": goods,
    }


def good(ref, desc, ctn, pcs, unit, total, net, gross) -> dict:
    return {
        "reference": ref, "description": desc, "package_count": ctn,
        "package_type": "CTN", "quantity_pieces": pcs, "unit_price": unit,
        "total_price": total, "net_weight": net, "gross_weight": gross,
        "weight_unit": "KG",
    }


def main() -> None:
    for d in (ALDER, COPPER, GOLDEN):
        d.mkdir(parents=True, exist_ok=True)

    write_pdf(ALDER / "D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf", digital_invoice(
        number="KAV-INV-2027-0117", date="2027-01-17", consignee=ALDER_NAME,
        consignee_addr=["88 Alder Street, Bayonne NJ 07002", "United States (US)  EIN 22-8841207"],
        po="AV-2027-0088", goods=D01_GOODS, packages=2100, net=16800.0,
        gross=18000.0, total=51060.0,
        total_words="fifty-one thousand and sixty US dollars",
        container="TRLU8841201", seal="SL884120", discharge="Northgate Terminal",
        vessel="MV Kavara Star", voyage="114N", shipped="19/01/2027",
        eta="09 Feb 2027",
        equiv_note="Net weight also stated as 37,038 lb for the US broker.",
        stamp_lines=["EXPORT CLEARED", "KAVARA PORT"], seed=7))
    invoice_photo().save(
        ALDER / "D-02_Invoice_photo_KAV-INV-2027-0121.jpg", quality=68)
    write_xlsx(ALDER / "D-03_Packing_List_KAV-PL-2027-0117.xlsx")
    write_image_pdf(ALDER / "D-04_Bill_of_Lading_TRLV8841207_scan.pdf",
                    [bill_of_lading()])
    write_image_pdf(ALDER / "D-05_Forwarder_scan_COO_and_CoA.pdf", [
        certificate_origin(), certificate_analysis(), separator_page(),
    ])

    write_pdf(COPPER / "E-01_Commercial_Invoice_KAV-INV-2027-0130.pdf", digital_invoice(
        number="KAV-INV-2027-0130", date="2027-01-30", consignee=COPPER_NAME,
        consignee_addr=["412 Copperline Way, Houston TX 77032", "United States (US)  EIN 74-8841217"],
        po="CP-2027-0042", goods=E01_GOODS, packages=1700, net=10600.0,
        gross=11500.0, total=33220.0,
        total_words="thirty-three thousand two hundred and twenty US dollars",
        container="TRLU8841217", seal="SL884131", discharge="Copperline Dock",
        vessel="MV Kavara Star", voyage="115S", shipped="01/02/2027",
        eta="24 Feb 2027",
        equiv_note="Reference only: EUR 30,617.51 at fixed rate 1.085.",
        stamp_lines=["EXPORT CLEARED", "KAVARA PORT"], seed=13))
    packing_scan().save(COPPER / "E-02_Packing_List_scan.png", optimize=True)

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
