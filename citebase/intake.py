"""File intake: digital/scanned PDF detection, page rendering, and multi-sheet Excel parsing."""

from __future__ import annotations

import hashlib
import io
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import openpyxl
import pypdf
import pypdfium2 as pdfium
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field

from citebase.config import DIGITAL_PDF_MIN_CHARS, PDF_RENDER_DPI
from citebase.models import CitebaseError, SheetDiscrepancy
from citebase.normalise import (
    normalise_container_number,
    parse_local_number,
    strip_accents,
    weights_equal,
)
from citebase.preprocess import (
    PagePreprocessReport,
    bypass_preprocess_report,
    enhance_document_image,
    enhance_document_image_with_info,
    estimate_skew_angle_deg,
    preprocess_page_image,
)

__all__ = [
    "IntakeValidationReport",
    "PreparedFile",
    "PreparedPage",
    "SignalMatch",
    "compute_sha256",
    "enhance_document_image",
    "enhance_document_image_with_info",
    "estimate_skew_angle_deg",
    "inspect_intake_document",
    "list_shipment_files",
    "prepare_file",
    "validate_intake_document",
]

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".jpg", ".jpeg", ".png", ".xlsx"})
_PDFIUM_LOCK = threading.Lock()


@dataclass
class PreparedPage:
    """One 1-based page or worksheet prepared for perception."""

    index: int
    kind: str  # "pdf_digital" | "pdf_scan" | "image" | "xlsx_sheet"
    text: str = ""
    raw_image_bytes: bytes | None = None
    image_bytes: bytes | None = None
    image_mime: str = "image/png"
    sheet_name: str | None = None
    preprocessing_note: str | None = None
    preprocess_report: PagePreprocessReport | None = None


@dataclass
class PreparedFile:
    """Intake representation of an uploaded shipment file."""

    path: Path
    file_name: str
    sha256: str
    extension: str
    pages: list[PreparedPage] = field(default_factory=list)
    skipped_sheets: list[tuple[int, str]] = field(default_factory=list)
    sheet_discrepancies: list[SheetDiscrepancy] = field(default_factory=list)


_NAMED_DOC_SIGNALS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Document Title",
        re.compile(
            r"\b(invoice|facture|factura|rechnung|packing\s+list|colisage|bill\s+of\s+lading|"
            r"connaissement|certificate|certificat|certificado|rapport\s+d.analyse)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Trade Parties",
        re.compile(
            r"\b(exporter|exportateur|shipper|consignee|destinataire|notify\s+party|carrier)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Commercial / Incoterms",
        re.compile(
            r"\b(incoterms|cfr|cif|fob|exw|fca|ddp|currency|usd|eur|aed|total)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Weights & Packages",
        re.compile(
            r"\b(weight|poids|peso|gross|brut|net|cartons?|ctns?|colis|packages|palettes|pcs)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Transport & Origin",
        re.compile(
            r"\b(container|conteneur|vessel|navire|voyage|port\s+of\s+loading|port\s+of\s+discharge|"
            r"origin|origine|hs\s*code|code\s*sh|lot)\b",
            re.IGNORECASE,
        ),
    ),
    ("Document Date", re.compile(r"\b(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{4}-\d{2}-\d{2})\b")),
    ("ISO-6346 Container", re.compile(r"\b[A-Z]{4}[\s\-]?[0-9]{6}[\s\-]?[0-9]\b")),
)


class SignalMatch(BaseModel):
    """Result of one trade-document structure check during Stage 01 Intake."""

    model_config = ConfigDict(extra="forbid")

    name: str
    matched: bool
    sample: str | None = None


class IntakeValidationReport(BaseModel):
    """Detailed Stage 01 Intake validity and trade-signal telemetry."""

    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    message: str
    readable_chars: int
    min_chars_required: int = 35
    signals_matched: int
    min_signals_required: int = 2
    signals: list[SignalMatch] = Field(default_factory=list)


def _evaluate_signals(text: str) -> list[SignalMatch]:
    out: list[SignalMatch] = []
    for label, rx in _NAMED_DOC_SIGNALS:
        m = rx.search(text)
        snippet = re.sub(r"\s+", " ", m.group(0)).strip()[:36] if m else None
        out.append(SignalMatch(name=label, matched=bool(m), sample=snippet))
    return out


def inspect_intake_document(
    prepared: PreparedFile,
    ocr_fn: Callable[[bytes], str] | None = None,
) -> IntakeValidationReport:
    """Inspect an uploaded file and return structured 7-signal trade-document telemetry."""
    if not prepared.pages:
        return IntakeValidationReport(
            is_valid=False,
            message="Rejected at intake: file has zero non-empty pages or worksheets.",
            readable_chars=0,
            signals_matched=0,
            signals=_evaluate_signals(""),
        )

    if prepared.extension == ".xlsx":
        total_lines = sum(len(p.text.splitlines()) for p in prepared.pages)
        combined_xlsx = "\n".join(p.text for p in prepared.pages)
        alnum_xlsx = sum(ch.isalnum() for ch in combined_xlsx)
        sigs = _evaluate_signals(combined_xlsx)
        hits = sum(1 for s in sigs if s.matched)
        if total_lines < 4:
            return IntakeValidationReport(
                is_valid=False,
                message="Rejected at intake: spreadsheet does not contain document data.",
                readable_chars=alnum_xlsx,
                signals_matched=hits,
                signals=sigs,
            )
        if hits < 2:
            return IntakeValidationReport(
                is_valid=False,
                message=(
                    "Rejected at intake: spreadsheet lacks commercial, "
                    "packing, or logistics fields."
                ),
                readable_chars=alnum_xlsx,
                signals_matched=hits,
                signals=sigs,
            )
        return IntakeValidationReport(
            is_valid=True,
            message=f"Valid spreadsheet document ({hits}/7 trade-document signals matched).",
            readable_chars=alnum_xlsx,
            signals_matched=hits,
            signals=sigs,
        )

    pages_to_scan = prepared.pages
    if (
        ocr_fn is not None
        and prepared.extension == ".pdf"
        and all(not p.text and p.image_bytes is None for p in pages_to_scan)
    ):
        pages_to_scan = _prepare_pdf(prepared.path, prepared.sha256, render_images=True).pages

    texts: list[str] = []
    for p in pages_to_scan:
        if p.text:
            texts.append(p.text)
        elif ocr_fn is not None:
            img_bytes = p.image_bytes
            if img_bytes is None and prepared.extension in {".jpg", ".jpeg", ".png"}:
                img_bytes = prepared.path.read_bytes()
            if img_bytes is not None:
                texts.append(ocr_fn(img_bytes))

    combined = "\n".join(texts)
    alnum_count = sum(ch.isalnum() for ch in combined)
    sigs = _evaluate_signals(combined)
    signal_hits = sum(1 for s in sigs if s.matched)

    if alnum_count < 35:
        return IntakeValidationReport(
            is_valid=False,
            message=(
                f"Rejected at intake: non-document image or blank scan "
                f"(only {alnum_count} readable characters detected)."
            ),
            readable_chars=alnum_count,
            signals_matched=signal_hits,
            signals=sigs,
        )

    if signal_hits < 2:
        return IntakeValidationReport(
            is_valid=False,
            message=(
                "Rejected at intake: image/file contains text, but no customs, invoice, "
                "packing, transport, or certificate structure was found."
            ),
            readable_chars=alnum_count,
            signals_matched=signal_hits,
            signals=sigs,
        )

    return IntakeValidationReport(
        is_valid=True,
        message=f"Valid document ({signal_hits}/7 trade-document signals matched).",
        readable_chars=alnum_count,
        signals_matched=signal_hits,
        signals=sigs,
    )


def validate_intake_document(
    prepared: PreparedFile,
    ocr_fn: Callable[[bytes], str] | None = None,
) -> tuple[bool, str]:
    """Check whether an uploaded file contains a plausible shipment/trade document."""
    rep = inspect_intake_document(prepared, ocr_fn=ocr_fn)
    return rep.is_valid, rep.message


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file's raw bytes."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def list_shipment_files(shipment_dir: Path) -> list[Path]:
    """List supported input files in deterministic sorted order, ignoring dotfiles."""
    if not shipment_dir.exists() or not shipment_dir.is_dir():
        raise CitebaseError(f"Shipment directory not found: {shipment_dir}")
    files = [
        p
        for p in sorted(shipment_dir.iterdir())
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not files:
        raise CitebaseError(f"No supported shipment files found in {shipment_dir}")
    return files


def prepare_file(path: Path, *, render_images: bool = True) -> PreparedFile:
    """Inspect a PDF, image, or Excel file and prepare page/sheet representations."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise CitebaseError(f"Unsupported file extension {ext!r} for {path.name}")
    digest = compute_sha256(path)
    if ext == ".pdf":
        return _prepare_pdf(path, digest, render_images=render_images)
    if ext in {".jpg", ".jpeg", ".png"}:
        return _prepare_image(path, digest, ext, render_images=render_images)
    return _prepare_xlsx(path, digest)


def _prepare_pdf(path: Path, sha256: str, *, render_images: bool = True) -> PreparedFile:
    reader = pypdf.PdfReader(str(path))
    pages: list[PreparedPage] = []
    scale = PDF_RENDER_DPI / 72.0

    rendered_pngs: list[bytes | None] = [None] * len(reader.pages)
    if render_images:
        # libpdfium's global C++ font mapper is not thread-safe; serialize PDFium calls.
        with _PDFIUM_LOCK:
            pdf_doc = pdfium.PdfDocument(str(path))
            try:
                for idx in range(len(reader.pages)):
                    pil_img = pdf_doc[idx].render(scale=scale).to_pil()
                    buf = io.BytesIO()
                    pil_img.save(buf, format="PNG")
                    rendered_pngs[idx] = buf.getvalue()
            finally:
                pdf_doc.close()

    for idx, page in enumerate(reader.pages):
        extracted_text = (page.extract_text() or "").replace("\x00", "").strip()
        is_digital = len(re.sub(r"\s+", "", extracted_text)) >= DIGITAL_PDF_MIN_CHARS
        kind = "pdf_digital" if is_digital else "pdf_scan"
        raw_png = rendered_pngs[idx]
        img_out = raw_png
        prep_note: str | None = None
        prep_rep: PagePreprocessReport | None = None
        if is_digital:
            prep_rep = bypass_preprocess_report(
                idx + 1, kind, "Born-digital vector PDF, raster warping skipped"
            )
        elif raw_png is not None:
            img_out, prep_rep = preprocess_page_image(raw_png, page=idx + 1, kind=kind)
            prep_note = ", ".join(prep_rep.operations) if prep_rep.operations else None
        pages.append(
            PreparedPage(
                index=idx + 1,
                kind=kind,
                text=extracted_text if is_digital else "",
                raw_image_bytes=raw_png,
                image_bytes=img_out,
                image_mime="image/png",
                preprocessing_note=prep_note,
                preprocess_report=prep_rep,
            )
        )
    return PreparedFile(
        path=path, file_name=path.name, sha256=sha256, extension=".pdf", pages=pages
    )


def _prepare_image(
    path: Path, sha256: str, ext: str, *, render_images: bool = True
) -> PreparedFile:
    raw_png: bytes | None = None
    img_bytes: bytes | None = None
    prep_note: str | None = None
    prep_rep: PagePreprocessReport | None = None
    mime = "image/png"
    if render_images:
        with Image.open(path) as im:
            transposed = ImageOps.exif_transpose(im)
            if transposed.mode not in ("RGB", "L"):
                transposed = transposed.convert("RGB")
            buf = io.BytesIO()
            transposed.save(buf, format="PNG")
            raw_png = buf.getvalue()
            img_bytes, prep_rep = preprocess_page_image(raw_png, page=1, kind="image")
            prep_note = ", ".join(prep_rep.operations) if prep_rep.operations else None
    page = PreparedPage(
        index=1,
        kind="image",
        raw_image_bytes=raw_png,
        image_bytes=img_bytes,
        image_mime=mime,
        preprocessing_note=prep_note,
        preprocess_report=prep_rep,
    )
    return PreparedFile(path=path, file_name=path.name, sha256=sha256, extension=ext, pages=[page])


def _prepare_xlsx(path: Path, sha256: str) -> PreparedFile:
    wb_val = openpyxl.load_workbook(str(path), data_only=True)
    wb_fml = openpyxl.load_workbook(str(path), data_only=False)
    pages: list[PreparedPage] = []
    skipped: list[tuple[int, str]] = []
    sheet_analyses: list[_SheetMetrics] = []

    for idx, sheet_name in enumerate(wb_val.sheetnames, start=1):
        ws_v = wb_val[sheet_name]
        ws_f = wb_fml[sheet_name]
        lines: list[str] = []
        for r in range(1, ws_v.max_row + 1):
            row_cells: list[str] = []
            for c in range(1, ws_v.max_column + 1):
                val = ws_v.cell(r, c).value
                fml = ws_f.cell(r, c).value
                coord = ws_v.cell(r, c).coordinate
                has_formula = isinstance(fml, str) and fml.startswith("=")
                if val is None and not has_formula:
                    continue
                cell_str = f"{coord}={val}"
                if has_formula:
                    cell_str += f" [formula:{fml}]"
                row_cells.append(cell_str)
            if row_cells:
                lines.append(" | ".join(row_cells))

        if not lines:
            skipped.append((idx, sheet_name))
            continue

        pages.append(
            PreparedPage(
                index=idx,
                kind="xlsx_sheet",
                sheet_name=sheet_name,
                text=f"=== Sheet {idx}: {sheet_name} ===\n" + "\n".join(lines),
                preprocess_report=bypass_preprocess_report(
                    idx, "xlsx_sheet", f"Structured Excel worksheet ({sheet_name})"
                ),
            )
        )
        metrics = _extract_sheet_metrics(sheet_name, ws_v, ws_f)
        if metrics is not None:
            sheet_analyses.append(metrics)

    discrepancies = _compare_workbook_sheets(sheet_analyses)
    return PreparedFile(
        path=path,
        file_name=path.name,
        sha256=sha256,
        extension=".xlsx",
        pages=pages,
        skipped_sheets=skipped,
        sheet_discrepancies=discrepancies,
    )


@dataclass
class _SheetMetrics:
    sheet_name: str
    totals: dict[str, tuple[str, float]]
    group_nets: dict[tuple[str, str, str], list[tuple[str, float]]]


def _cell_number(ws, ws_fml, r: int, c: int) -> float | None:
    """Numeric cell value, evaluating simple =SUM(A1:A9) formulas when uncached."""
    val = ws.cell(r, c).value
    if val is not None:
        try:
            return parse_local_number(val)
        except (ValueError, TypeError):
            return None
    fml = ws_fml.cell(r, c).value if ws_fml is not None else None
    if isinstance(fml, str):
        m = re.fullmatch(r"=SUM\(([A-Z]+)(\d+):([A-Z]+)(\d+)\)", fml.replace(" ", ""))
        if m:
            from openpyxl.utils import column_index_from_string

            c1, r1, c2, r2 = (
                column_index_from_string(m.group(1)),
                int(m.group(2)),
                column_index_from_string(m.group(3)),
                int(m.group(4)),
            )
            total = 0.0
            for rr in range(r1, r2 + 1):
                for cc in range(c1, c2 + 1):
                    v = ws.cell(rr, cc).value
                    if isinstance(v, (int, float)):
                        total += float(v)
            return total
    return None


def _extract_sheet_metrics(
    sheet_name: str,
    ws: openpyxl.worksheet.worksheet.Worksheet,
    ws_fml=None,
) -> _SheetMetrics | None:
    """Locate package/net/gross columns and grand-total / per-(cntr,ref,lot) sums on a sheet."""
    col_roles: dict[str, int] = {}
    header_bottom = min(ws.max_row, 15)
    for r in range(1, header_bottom + 1):
        for c in range(1, ws.max_column + 1):
            raw = ws.cell(r, c).value
            if not isinstance(raw, str):
                continue
            label = strip_accents(raw.lower()).strip()
            if (
                any(k in label for k in ("colis", "ctn", "carton", "packages"))
                and "pieces" not in label
            ):
                col_roles.setdefault("total_packages", c)
            elif label.startswith("net") or "poids net" in label or label == "net (kg)":
                col_roles.setdefault("net_weight", c)
            elif label.startswith("brut") or "gross" in label or label == "brut (kg)":
                col_roles.setdefault("gross_weight", c)
            elif "conteneur" in label or "container" in label:
                col_roles.setdefault("container", c)
            elif label.startswith("ref"):
                col_roles.setdefault("reference", c)
            elif label == "lot" or label.startswith("lot "):
                col_roles.setdefault("lot", c)

    if not col_roles:
        return None

    totals: dict[str, tuple[str, float]] = {}
    group_nets: dict[tuple[str, str, str], list[tuple[str, float]]] = {}
    current_cntr = ""

    for r in range(1, ws.max_row + 1):
        row_text = " ".join(
            strip_accents(str(ws.cell(r, c).value).lower())
            for c in range(1, ws.max_column + 1)
            if ws.cell(r, c).value is not None
        )
        is_subtotal = "sous-total" in row_text or "subtotal" in row_text
        is_grand_total = ("total" in row_text) and not is_subtotal

        if is_grand_total:
            for field_key in ("total_packages", "net_weight", "gross_weight"):
                col = col_roles.get(field_key)
                if col is not None:
                    val = _cell_number(ws, ws_fml, r, col)
                    if val is not None:
                        totals[field_key] = (ws.cell(r, col).coordinate, val)
            continue

        if is_subtotal:
            continue

        cntr_col = col_roles.get("container")
        if cntr_col and ws.cell(r, cntr_col).value:
            cand, err = normalise_container_number(str(ws.cell(r, cntr_col).value))
            if err is None:
                current_cntr = cand

        ref_col, lot_col, net_col = (
            col_roles.get("reference"),
            col_roles.get("lot"),
            col_roles.get("net_weight"),
        )
        if (
            ref_col
            and net_col
            and ws.cell(r, ref_col).value
            and ws.cell(r, net_col).value is not None
        ):
            ref_val = str(ws.cell(r, ref_col).value).strip()
            if ref_val.lower().startswith("ref"):
                continue
            lot_val = (
                str(ws.cell(r, lot_col).value).strip()
                if lot_col and ws.cell(r, lot_col).value
                else ""
            )
            try:
                net_num = parse_local_number(ws.cell(r, net_col).value)
                key = (current_cntr, ref_val.upper(), lot_val.upper())
                group_nets.setdefault(key, []).append((ws.cell(r, net_col).coordinate, net_num))
            except ValueError:
                pass

    return (
        _SheetMetrics(sheet_name=sheet_name, totals=totals, group_nets=group_nets)
        if totals
        else None
    )


def _compare_workbook_sheets(sheets: list[_SheetMetrics]) -> list[SheetDiscrepancy]:
    """Detect conflicts between summary and detail worksheets within the same workbook."""
    if len(sheets) < 2:
        return []
    primary = sheets[0]
    findings: list[SheetDiscrepancy] = []
    for secondary in sheets[1:]:
        for field_key in ("total_packages", "net_weight", "gross_weight"):
            if field_key not in primary.totals or field_key not in secondary.totals:
                continue
            p_cell, p_val = primary.totals[field_key]
            s_cell, s_val = secondary.totals[field_key]
            equal = (
                int(round(p_val)) == int(round(s_val))
                if field_key == "total_packages"
                else weights_equal(p_val, s_val)
            )
            if not equal:
                findings.append(
                    SheetDiscrepancy(
                        field_name=field_key,
                        primary_sheet=primary.sheet_name,
                        primary_cell=p_cell,
                        primary_value=p_val,
                        secondary_sheet=secondary.sheet_name,
                        secondary_cell=s_cell,
                        secondary_value=s_val,
                        unit=None if field_key == "total_packages" else "KG",
                    )
                )

        # Pinpoint which (container, reference, lot) group caused any net_weight conflict
        for key, p_entries in primary.group_nets.items():
            if key not in secondary.group_nets:
                continue
            s_entries = secondary.group_nets[key]
            p_sum = sum(v for _, v in p_entries)
            s_sum = sum(v for _, v in s_entries)
            if not weights_equal(p_sum, s_sum):
                p_cells = ",".join(c for c, _ in p_entries)
                s_cells = (
                    f"{s_entries[0][0]}:{s_entries[-1][0]}"
                    if len(s_entries) > 2
                    else ",".join(c for c, _ in s_entries)
                )
                cntr, ref, lot = key
                findings.append(
                    SheetDiscrepancy(
                        field_name=f"goods[{ref}/{lot or cntr}].net_weight",
                        primary_sheet=primary.sheet_name,
                        primary_cell=p_cells,
                        primary_value=p_sum,
                        secondary_sheet=secondary.sheet_name,
                        secondary_cell=s_cells,
                        secondary_value=s_sum,
                        unit="KG",
                    )
                )
    return findings
