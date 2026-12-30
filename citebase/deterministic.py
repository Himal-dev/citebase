"""Offline deterministic extractor for born-digital PDFs and spreadsheets.

This engine reads the text layer of digital PDFs and the cells of XLSX
workbooks. It does not read scans or photos. For those it returns an
explicit low-confidence placeholder so reconciliation flags the document
for a vision engine instead of inventing values.
"""

from __future__ import annotations

import re
from pathlib import Path

from citebase.intake import list_shipment_files, prepare_file  # noqa: F401  (re-export convenience)
from citebase.models import (
    DocumentExtraction,
    ExtractedDocument,
    ExtractedGoodLine,
    ExtractionRunUsage,
    Party,
)

_LABELS = {
    "document_number": r"(?:Invoice No|Packing List No|Document No)[: ]+([A-Z0-9-]+)",
    "document_date": r"Date[: ]+(\d{4}-\d{2}-\d{2})",
    "exporter": r"Exporter[: ]+(.+)",
    "consignee": r"Consignee[: ]+(.+)",
    "incoterms": r"Incoterms[: ]+([A-Z]{3})",
    "currency": r"Currency[: ]+([A-Z]{3})",
    "total_amount": r"Total Amount[: ]+([\d,]+\.\d{2})",
    "total_packages": r"Total Packages[: ]+([\d,]+)",
    "net_weight": r"Net Weight[: ]+([\d,]+\.?\d*) ?(KG|LB|MT)",
    "gross_weight": r"Gross Weight[: ]+([\d,]+\.?\d*) ?(KG|LB|MT)",
    "country_of_origin": r"Country of Origin[: ]+([A-Z]{2})",
    "mbl_number": r"MBL No[: ]+([A-Z0-9]+)",
    "carrier_name": r"Carrier[: ]+(.+)",
    "vessel_name": r"Vessel[: ]+(.+)",
    "port_of_loading": r"Port of Loading[: ]+(.+)",
    "port_of_discharge": r"Port of Discharge[: ]+(.+)",
}
_GOOD_RE = re.compile(
    r"(KV-[A-Z]{2}-[A-Z0-9]+) \| ([^|]+) \| ([\d,]+) CTN \| ([\d,]+) PCS \| "
    r"unit ([\d,]+\.\d{2}) \| total ([\d,]+\.\d{2}) \| net ([\d,]+\.?\d*) KG \| "
    r"gross ([\d,]+\.?\d*) KG"
)


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def parse_labelled_text(file: str, text: str, pages: list[int]) -> DocumentExtraction:
    upper = text.upper()
    if "COMMERCIAL INVOICE" in upper:
        doc_type = "commercial_invoice"
    elif "PACKING LIST" in upper:
        doc_type = "packing_list"
    elif "BILL OF LADING" in upper:
        doc_type = "bill_of_lading"
    elif "CERTIFICATE OF ORIGIN" in upper:
        doc_type = "certificate_of_origin"
    elif "CERTIFICATE OF ANALYSIS" in upper:
        doc_type = "certificate_of_analysis"
    else:
        doc_type = "other"

    def find(key: str) -> str | None:
        m = re.search(_LABELS[key], text)
        return m.group(1).strip() if m else None

    goods = [
        ExtractedGoodLine(
            reference=m.group(1),
            description=m.group(2).strip(),
            package_count=int(_num(m.group(3))),
            package_type="CTN",
            quantity_pieces=int(_num(m.group(4))),
            unit_price=_num(m.group(5)),
            total_price=_num(m.group(6)),
            net_weight=_num(m.group(7)),
            gross_weight=_num(m.group(8)),
            weight_unit="KG",
        )
        for m in _GOOD_RE.finditer(text)
    ]
    net = re.search(_LABELS["net_weight"], text)
    gross = re.search(_LABELS["gross_weight"], text)
    ext = DocumentExtraction(
        file=file,
        pages=pages,
        document_type=doc_type,  # type: ignore[arg-type]
        document_number=find("document_number"),
        document_date=find("document_date"),
        exporter=Party(name=find("exporter")) if find("exporter") else None,
        consignee=Party(name=find("consignee")) if find("consignee") else None,
        incoterms=find("incoterms"),
        currency=find("currency"),
        total_amount=_num(find("total_amount")) if find("total_amount") else None,
        total_packages=int(_num(find("total_packages"))) if find("total_packages") else None,
        net_weight=_num(net.group(1)) if net else None,
        gross_weight=_num(gross.group(1)) if gross else None,
        weight_unit=(net.group(2) if net else gross.group(2) if gross else None),  # type: ignore[arg-type]
        country_of_origin=find("country_of_origin"),
        mbl_number=find("mbl_number"),
        carrier_name=find("carrier_name"),
        vessel_name=find("vessel_name"),
        port_of_loading=find("port_of_loading"),
        port_of_discharge=find("port_of_discharge"),
        goods=goods,
        field_confidence={"document_number": 0.99, "total_amount": 0.99} if goods else {},
    )
    return ext


class DeterministicExtractor:
    """ExtractionBackend-compatible offline engine. No keys, no network."""

    def extract_file(
        self, path: Path, tenant_id: str
    ) -> tuple[list[ExtractedDocument], ExtractionRunUsage]:
        prepared = prepare_file(path, render_images=False)
        if path.suffix.lower() == ".xlsx":
            ext = _parse_xlsx(path)
            return [
                ExtractedDocument(
                    extraction=ext,
                    file_sha256=prepared.sha256,
                    sheet_discrepancies=prepared.sheet_discrepancies,
                    provenance={"engine": "deterministic", "source": "workbook cells"},
                )
            ], ExtractionRunUsage()
        docs: list[ExtractedDocument] = []
        for page in prepared.pages:
            if page.text and len(page.text) > 50:
                ext = parse_labelled_text(path.name, page.text, [page.index])
                docs.append(
                    ExtractedDocument(
                        extraction=ext,
                        file_sha256=prepared.sha256,
                        sheet_discrepancies=prepared.sheet_discrepancies,
                        provenance={"engine": "deterministic", "page": str(page.index)},
                    )
                )
        if not docs:
            # Scan or photo: refuse to invent values. Flag for a vision engine.
            ext = DocumentExtraction(
                file=path.name,
                pages=[p.index for p in prepared.pages] or [1],
                document_type="other",
                missing_fields=["document_number", "document_date", "goods"],
                field_confidence={},
            )
            docs.append(
                ExtractedDocument(
                    extraction=ext,
                    file_sha256=prepared.sha256,
                    provenance={
                        "engine": "deterministic",
                        "note": "no text layer; needs a vision engine",
                    },
                )
            )
        return docs, ExtractionRunUsage()


def _parse_xlsx(path: Path) -> DocumentExtraction:
    """Read label/value cells and goods rows from the first worksheet."""
    import openpyxl

    wb = openpyxl.load_workbook(str(path), data_only=True)
    ws = wb[wb.sheetnames[0]]
    labels: dict[str, object] = {}
    goods: list[ExtractedGoodLine] = []
    for row in ws.iter_rows(values_only=True):
        cells = [c for c in row if c is not None]
        if len(cells) >= 2 and isinstance(cells[0], str) and cells[0].endswith(":"):
            labels[cells[0][:-1].strip().lower()] = cells[1]
        if cells and isinstance(cells[0], str) and cells[0].startswith("KV-"):
            vals = list(row)
            goods.append(
                ExtractedGoodLine(
                    reference=str(vals[0]),
                    description=str(vals[1]) if vals[1] else None,
                    package_count=int(vals[2]) if vals[2] is not None else None,
                    package_type="CTN",
                    quantity_pieces=int(vals[3]) if vals[3] is not None else None,
                    net_weight=float(vals[4]) if vals[4] is not None else None,
                    gross_weight=float(vals[5]) if vals[5] is not None else None,
                    weight_unit="KG",
                )
            )
    def s(key: str) -> str | None:
        v = labels.get(key)
        return str(v) if v is not None else None
    def f(key: str) -> float | None:
        v = labels.get(key)
        return float(v) if isinstance(v, (int, float)) else None
    return DocumentExtraction(
        file=path.name,
        pages=[1],
        document_type="packing_list",
        document_number=s("packing list no"),
        document_date=s("date"),
        exporter=Party(name=s("exporter")) if s("exporter") else None,
        consignee=Party(name=s("consignee")) if s("consignee") else None,
        total_packages=int(f("total packages")) if f("total packages") else None,
        net_weight=f("net weight (kg)") or (sum(g.net_weight or 0 for g in goods) or None),
        gross_weight=f("gross weight (kg)") or (sum(g.gross_weight or 0 for g in goods) or None),
        weight_unit="KG",
        goods=goods,
        field_confidence={"document_number": 0.99},
    )
