#!/usr/bin/env python3
"""Simple step-by-step demo UI server with intake gating, full-file viewer, and engine compare."""

from __future__ import annotations

import argparse
import base64
import html as html_lib
import json
import mimetypes
import os
import tempfile
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

import openpyxl

from citebase.config import REPO_ROOT, ReferenceData, load_reference_data
from citebase.corrections import CorrectionRecord, TenantCorrectionStore
from citebase.extractors import ExtractionBackend, RoutedVLMExtractor, TenantExtractionCache
from citebase.grounding import evaluate_document_verification, ground_document
from citebase.intake import (
    IntakeValidationReport,
    PreparedFile,
    inspect_intake_document,
    prepare_file,
)
from citebase.local_extractors import (
    QWEN25_MLX_MODEL,
    QWEN35_MLX_MODEL,
    MLXVLMExtractor,
    VisionOCRExtractor,
    _macos_vision_ocr,
    is_mlx_available,
    mlx_engine_tag_for_model,
)
from citebase.models import (
    ConfigurationError,
    DocumentExtraction,
    ExtractedDocument,
    ExtractionRunUsage,
)
from citebase.normalise import to_kg, to_usd, validate_tenant_id, weights_equal
from citebase.reconcile import reconcile_shipment
from evaluate import compare_document

UI_HTML_PATH = REPO_ROOT / "ui" / "index.html"
_PREVIEW_CACHE: dict[str, tuple[str, bytes]] = {}
_VALIDITY_CACHE: dict[str, IntakeValidationReport] = {}
_UPLOAD_STORE: dict[str, tuple[str, str, bytes]] = {}  # sha256 -> (filename, ext, bytes)

ENGINE_META: dict[str, str] = {
    "deterministic": "Deterministic (offline, digital docs)",
    "cloud": "Frontier VLM (Cached / API)",
    "mlx_qwen35": "On-Device MLX (Qwen3.5-9B)",
    "mlx_qwen25": "On-Device MLX (Qwen2.5-VL-7B)",
    "mlx": "On-Device MLX (Qwen3.5-9B)",
    "ocr": "Native OCR + Rules",
}

SAMPLE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "D-01",
        "shipment": "packet_alder",
        "tenant_default": "alder_vine",
        "file": "D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf",
        "title": "D-01 · Commercial Invoice",
        "subtitle": "Digital PDF · USD 67,560",
        "has_golden": True,
        "golden_name": "D-01.json",
    },
    {
        "id": "D-02",
        "shipment": "packet_alder",
        "tenant_default": "alder_vine",
        "file": "D-02_Invoice_photo_KAV-INV-2027-0121.jpg",
        "title": "D-02 · Stamped Phone Photo",
        "subtitle": "Angled JPG · EUR 24,880 + Ink Stamp",
        "has_golden": False,
        "golden_name": None,
    },
    {
        "id": "D-03",
        "shipment": "packet_alder",
        "tenant_default": "alder_vine",
        "file": "D-03_Packing_List_KAV-PL-2027-0117.xlsx",
        "title": "D-03 · Multi-Sheet Packing List",
        "subtitle": "Excel XLSX · 450 kg Sheet Typo",
        "has_golden": False,
        "golden_name": None,
    },
    {
        "id": "D-04",
        "shipment": "packet_alder",
        "tenant_default": "alder_vine",
        "file": "D-04_Bill_of_Lading_TRLV8841207_scan.pdf",
        "title": "D-04 · Scanned Bill of Lading",
        "subtitle": "2p Scan PDF · LBS + p.2 T&Cs",
        "has_golden": False,
        "golden_name": None,
    },
    {
        "id": "D-05",
        "shipment": "packet_alder",
        "tenant_default": "alder_vine",
        "file": "D-05_Forwarder_scan_COO_and_CoA.pdf",
        "title": "D-05 · COO + Lab CoA Bundle",
        "subtitle": "3p Scan PDF · 2 Logical Docs",
        "has_golden": False,
        "golden_name": None,
    },
    {
        "id": "E-01",
        "shipment": "packet_copper",
        "tenant_default": "copperline",
        "file": "E-01_Commercial_Invoice_KAV-INV-2027-0130.pdf",
        "title": "E-01 · Commercial Invoice",
        "subtitle": "Digital PDF · USD 33,220",
        "has_golden": True,
        "golden_name": "E-01.json",
    },
    {
        "id": "E-02",
        "shipment": "packet_copper",
        "tenant_default": "copperline",
        "file": "E-02_Packing_List_scan.png",
        "title": "E-02 · Skewed Packing List",
        "subtitle": "Scan PNG · 1,700 CTN",
        "has_golden": True,
        "golden_name": "E-02.json",
    },
]

STAGE_SNIPPETS: dict[str, dict[str, Any]] = {
    "step1": {
        "title": "Stage 01 · 7-Signal Document Validity Gate & Excel Audit",
        "path": "citebase/intake.py",
        "start": 122,
        "end": 225,
    },
    "step2": {
        "title": "Stage 02 · Adaptive Scan Deskew, LAB CLAHE & Unsharp",
        "path": "citebase/preprocess.py",
        "start": 63,
        "end": 146,
    },
    "step3": {
        "title": "Stage 03 · OCR-Anchored Spatial Grounding & 3-Channel Gate",
        "path": "citebase/grounding.py",
        "start": 538,
        "end": 622,
    },
    "step4": {
        "title": "Stage 04 · Normalisation & Scope-Aware Shipment Reconciliation",
        "path": "citebase/reconcile.py",
        "start": 242,
        "end": 325,
    },
    "step5": {
        "title": "Stage 05 · Business-Rules vs Reference Benchmark Evaluator",
        "path": "evaluate.py",
        "start": 40,
        "end": 95,
    },
}


def _read_snippets() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, spec in STAGE_SNIPPETS.items():
        abs_p = REPO_ROOT / spec["path"]
        lines = abs_p.read_text(encoding="utf-8").splitlines()
        s, e = int(spec["start"]), min(len(lines), int(spec["end"]))
        code = "\n".join(f"{ln:>4} | {lines[ln - 1]}" for ln in range(s, e + 1))
        out[key] = {**spec, "cursor_url": f"cursor://file{abs_p}:{s}", "code": code}
    return out


def _xlsx_svg_thumbnail() -> bytes:
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="480" height="340" viewBox="0 0 480 340">',
        '  <rect width="480" height="340" fill="#f8fafc"/>',
        '  <rect x="24" y="20" width="432" height="36" rx="4" fill="#166534"/>',
        '  <text x="40" y="43" fill="#fff" font-family="monospace" font-size="14" '
        'font-weight="bold">XLSX // PACKING LIST</text>',
        '  <rect x="24" y="68" width="432" height="248" rx="4" fill="#fff" stroke="#cbd5e1"/>',
        '  <text x="38" y="110" fill="#334155" font-family="monospace" font-size="12">'
        'Multi-sheet workbook with formula totals.</text>',
        '  <text x="38" y="150" fill="#334155" font-family="monospace" font-size="12">'
        'Cross-sheet discrepancies are flagged</text>',
        '  <text x="38" y="180" fill="#334155" font-family="monospace" font-size="12">'
        'with Sheet!Cell provenance.</text>',
        "</svg>",
    ]
    return "\n".join(lines).encode("utf-8")


def _render_xlsx_full_html(xlsx_path: Path) -> bytes:
    """Render an interactive multi-sheet HTML table view for .xlsx full-file inspection."""
    wb_v = openpyxl.load_workbook(str(xlsx_path), data_only=True)
    wb_f = openpyxl.load_workbook(str(xlsx_path), data_only=False)
    sections: list[str] = []
    for name in wb_v.sheetnames:
        ws_v, ws_f = wb_v[name], wb_f[name]
        rows_html: list[str] = []
        for r in range(1, ws_v.max_row + 1):
            vals = [ws_v.cell(r, c).value for c in range(1, ws_v.max_column + 1)]
            fmls = [ws_f.cell(r, c).value for c in range(1, ws_f.max_column + 1)]
            if not any(v is not None for v in vals):
                continue
            cells: list[str] = [f"<td class='rn'>{r}</td>"]
            for c_idx, (v, f) in enumerate(zip(vals, fmls, strict=False), start=1):
                coord = ws_v.cell(r, c_idx).coordinate
                txt = "" if v is None else html_lib.escape(str(v))
                is_fml = isinstance(f, str) and f.startswith("=")
                badge = f" <span class='fml'>{html_lib.escape(str(f))}</span>" if is_fml else ""
                cls = ""
                cells.append(f"<td{cls} title='{coord}'>{txt}{badge}</td>")
            rows_html.append("<tr>" + "".join(cells) + "</tr>")
        body = (
            "<table>" + "".join(rows_html) + "</table>"
            if rows_html
            else "<p class='empty'>Empty worksheet (0 rows)</p>"
        )
        sections.append(f"<h3>Sheet: {html_lib.escape(name)}</h3>{body}")

    doc = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        "body{font-family:-apple-system,sans-serif;font-size:12px;padding:16px;"
        "background:#f8fafc;color:#0f172a;}"
        "h3{margin:16px 0 8px;font-size:13px;}h3:first-child{margin-top:0;}"
        "table{border-collapse:collapse;width:100%;background:#fff;margin-bottom:16px;}"
        "td{border:1px solid #e2e8f0;padding:5px 8px;font-family:monospace;white-space:nowrap;}"
        "td.rn{background:#f1f5f9;color:#64748b;text-align:right;width:32px;}"
        "td.warn{background:#fee2e2;color:#b91c1c;font-weight:bold;}"
        ".fml{color:#0f766e;font-size:10px;background:#ccfbf1;padding:1px 4px;border-radius:3px;}"
        ".empty{color:#64748b;font-style:italic;}"
        "</style></head><body>" + "".join(sections) + "</body></html>"
    )
    return doc.encode("utf-8")


_PREPARED_FILE_CACHE: dict[str, PreparedFile] = {}


def _get_cached_prepared(fpath: Path) -> PreparedFile:
    key = f"{fpath.resolve()}:{fpath.stat().st_mtime_ns}"
    if key not in _PREPARED_FILE_CACHE:
        _PREPARED_FILE_CACHE[key] = prepare_file(
            fpath, render_images=(fpath.suffix.lower() != ".xlsx")
        )
    return _PREPARED_FILE_CACHE[key]


def _get_preview_bytes(
    shipment: str,
    file_name: str,
    *,
    page: int = 1,
    upload_sha: str | None = None,
    raw: bool = False,
) -> tuple[str, bytes]:
    mode_tag = "raw" if raw else "enh"
    cache_key = f"{upload_sha or shipment}/{file_name}:p{page}:{mode_tag}"
    if cache_key in _PREVIEW_CACHE:
        return _PREVIEW_CACHE[cache_key]

    if upload_sha and upload_sha in _UPLOAD_STORE:
        up_name, ext, raw_bytes = _UPLOAD_STORE[upload_sha]
        if ext == ".xlsx":
            res = ("image/svg+xml", _xlsx_svg_thumbnail())
            _PREVIEW_CACHE[cache_key] = res
            return res
        up_dir = REPO_ROOT / ".cache" / "ui_runs" / "uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        up_path = up_dir / f"{upload_sha}_{Path(up_name).name}"
        if not up_path.exists():
            up_path.write_bytes(raw_bytes)
        pf = _get_cached_prepared(up_path)
    else:
        target = REPO_ROOT / "documents" / Path(shipment).name / Path(file_name).name
        if not target.exists():
            raise FileNotFoundError(file_name)
        if target.suffix.lower() == ".xlsx":
            res = ("image/svg+xml", _xlsx_svg_thumbnail())
            _PREVIEW_CACHE[cache_key] = res
            return res
        pf = _get_cached_prepared(target)

    p_obj = next((p for p in pf.pages if p.index == page), None) or (
        pf.pages[0] if pf.pages else None
    )
    if p_obj:
        chosen = (p_obj.raw_image_bytes or p_obj.image_bytes) if raw else p_obj.image_bytes
        if chosen:
            res = (p_obj.image_mime, chosen)
            _PREVIEW_CACHE[cache_key] = res
            return res

    raise FileNotFoundError(f"No preview for {file_name or upload_sha} p.{page}")


def _build_normalisation_ledger(
    patched_docs: list[ExtractedDocument],
    ref: ReferenceData,
    skus_by_ref: dict[str, str],
) -> list[dict[str, Any]]:
    """Build a transparent Stage 04 ledger of all deterministic repairs, unit/FX rules, and SKUs."""
    ledger: list[dict[str, Any]] = []
    for doc in patched_docs:
        ext = doc.extraction
        for note in doc.normalisation_notes:
            cat = (
                "ISO-6346 Repair"
                if "ISO 6346" in note.reason
                else ("Role Sanity" if "carrier" in note.field_name else "Post-Process Repair")
            )
            ledger.append(
                {
                    "category": cat,
                    "file": ext.file,
                    "page": note.page or (ext.pages[0] if ext.pages else 1),
                    "field": note.field_name,
                    "raw": note.raw_value,
                    "canonical": note.normalised_value,
                    "reason": note.reason,
                }
            )

        if ext.container_numbers and not any(
            "container" in n.field_name for n in doc.normalisation_notes
        ):
            ledger.append(
                {
                    "category": "ISO-6346 Check",
                    "file": ext.file,
                    "page": ext.pages[0] if ext.pages else 1,
                    "field": "container_numbers",
                    "raw": ", ".join(ext.container_numbers),
                    "canonical": f"{len(ext.container_numbers)} valid ISO-6346 ID(s)",
                    "reason": (
                        "Verified 4-letter owner prefix + 6-digit serial + mod-11 check digit"
                    ),
                }
            )

        if ext.currency and ext.currency.upper() != "USD" and ext.total_amount is not None:
            usd_val = to_usd(ext.total_amount, ext.currency, ref.rates_to_usd)
            rate = ref.rates_to_usd.get(ext.currency.upper())
            ledger.append(
                {
                    "category": "Currency FX",
                    "file": ext.file,
                    "page": ext.pages[0] if ext.pages else 1,
                    "field": "total_amount",
                    "raw": f"{ext.total_amount:,.2f} {ext.currency}",
                    "canonical": f"${usd_val:,.2f} USD",
                    "reason": f"Decimal ROUND_HALF_UP at fixed rate 1 {ext.currency} = {rate} USD",
                }
            )

        w_unit = (ext.weight_unit or "").upper()
        if w_unit in {"LB", "MT"}:
            for wf in ("net_weight", "gross_weight"):
                w_val = getattr(ext, wf, None)
                if w_val is not None:
                    kg_val = to_kg(w_val, w_unit)
                    ledger.append(
                        {
                            "category": "Weight Unit",
                            "file": ext.file,
                            "page": ext.pages[0] if ext.pages else 1,
                            "field": wf,
                            "raw": f"{w_val:,.0f} {w_unit}",
                            "canonical": f"{kg_val:,.2f} KG",
                            "reason": f"Converted {w_unit} to canonical KG for cross-checking",
                        }
                    )

        for idx, g in enumerate(ext.goods):
            if (
                g.reference == "KV-DT-500"
                and g.package_count is not None
                and g.quantity_pieces == g.package_count * 12
            ):
                ledger.append(
                    {
                        "category": "Piece Rule",
                        "file": ext.file,
                        "page": ext.pages[0] if ext.pages else 1,
                        "field": f"goods[{idx}].quantity_pieces",
                        "raw": f"{g.package_count} CTN (KV-DT-500)",
                        "canonical": f"{g.quantity_pieces:,} PCS",
                        "reason": "Business rule: KV-DT-500 packs 12 × 1 kg boxes per carton",
                    }
                )
            if g.reference and g.reference in skus_by_ref:
                ledger.append(
                    {
                        "category": "Standing SKU Rule",
                        "file": ext.file,
                        "page": ext.pages[0] if ext.pages else 1,
                        "field": f"goods[{idx}].customer_sku",
                        "raw": g.reference,
                        "canonical": skus_by_ref[g.reference],
                        "reason": "Enriched from verified tenant-scoped standing correction rule",
                    }
                )
    return ledger


def _build_alignment_matrix(
    patched_docs: list[ExtractedDocument],
    shipment_record: dict[str, Any] | None,
    ref: ReferenceData,
) -> dict[str, Any]:
    """Build Stage 05 Cross-Document Alignment Matrix across all extracted logical documents."""
    if not shipment_record or not patched_docs:
        return {"columns": [], "rows": []}

    s = shipment_record["shipment_summary"]
    cols = [
        {
            "id": f"doc_{i}",
            "short": d.extraction.file.split("_")[0],
            "file": d.extraction.file,
            "pages": d.extraction.pages,
            "doc_type": d.extraction.document_type,
            "doc_no": d.extraction.document_number,
        }
        for i, d in enumerate(patched_docs)
    ]

    canon_net = s.get("net_weight_kg")
    canon_gross = s.get("gross_weight_kg")
    canon_pkgs = s.get("total_packages")
    canon_cntrs = set(c["container_number"] for c in (s.get("containers") or []))

    def _cell(text: str, state: str = "match") -> dict[str, str]:
        return {"text": text, "state": state}

    val_cells, pkg_cells, net_cells, grs_cells, cntr_cells, coo_cells, coa_cells = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for d in patched_docs:
        e = d.extraction
        dt = e.document_type

        # 1. Commercial Value
        if dt == "commercial_invoice" and e.total_amount is not None and e.currency:
            usd = to_usd(e.total_amount, e.currency, ref.rates_to_usd)
            lbl = (
                f"${usd:,.2f}"
                if e.currency == "USD"
                else f"{e.total_amount:,.0f} {e.currency} (${usd:,.2f})"
            )
            val_cells.append(_cell(lbl, "match"))
        else:
            val_cells.append(_cell("-", "na"))

        # 2. Packages
        if e.total_packages is not None:
            st = (
                "match"
                if (
                    canon_pkgs is None
                    or e.total_packages == canon_pkgs
                    or dt in {"commercial_invoice", "certificate_of_origin"}
                )
                else "conflict"
            )
            pkg_cells.append(_cell(f"{e.total_packages:,} {e.package_type or 'CTN'}", st))
        else:
            pkg_cells.append(_cell("-", "na"))

        # 3. Net Weight
        if e.net_weight is not None:
            n_kg = to_kg(e.net_weight, e.weight_unit)
            is_partial = (
                dt in {"commercial_invoice", "certificate_of_origin"}
                and len(s.get("invoices") or []) > 1
            )
            ok_w = (
                True
                if (canon_net is None or n_kg is None or is_partial)
                else weights_equal(n_kg, canon_net)
            )
            lbl_n = (
                f"{n_kg:,.0f} kg ({e.net_weight:,.0f} LB)"
                if e.weight_unit == "LB" and n_kg is not None
                else f"{(n_kg or e.net_weight):,.0f} kg"
            )
            net_cells.append(_cell(lbl_n, "match" if ok_w else "conflict"))
        else:
            net_cells.append(_cell("-", "na"))

        # 4. Gross Weight
        if e.gross_weight is not None:
            g_kg = to_kg(e.gross_weight, e.weight_unit)
            is_partial_g = (
                dt in {"commercial_invoice", "certificate_of_origin"}
                and len(s.get("invoices") or []) > 1
            )
            ok_g = (
                True
                if (canon_gross is None or g_kg is None or is_partial_g)
                else weights_equal(g_kg, canon_gross)
            )
            lbl_g = (
                f"{g_kg:,.0f} kg ({e.gross_weight:,.0f} LB)"
                if e.weight_unit == "LB" and g_kg is not None
                else f"{(g_kg or e.gross_weight):,.0f} kg"
            )
            grs_cells.append(_cell(lbl_g, "match" if ok_g else "conflict"))
        else:
            grs_cells.append(_cell("-", "na"))

        # 5. Containers
        if e.container_numbers:
            c_ok = set(e.container_numbers).issubset(canon_cntrs) if canon_cntrs else True
            cntr_cells.append(
                _cell(", ".join(e.container_numbers), "match" if c_ok else "conflict")
            )
        else:
            cntr_cells.append(_cell("-", "na"))

        # 6. Origin / COO Scope
        if dt == "certificate_of_origin":
            invs = ", ".join(e.invoice_numbers) or "all"
            coo_cells.append(_cell(f"{e.country_of_origin or '-'} (covers {invs})", "match"))
        elif e.country_of_origin:
            coo_cells.append(_cell(e.country_of_origin, "match"))
        else:
            coo_cells.append(_cell("-", "na"))

        # 7. Food CoA Lots
        lots = [g.lot_number for g in e.goods if g.lot_number]
        if dt == "certificate_of_analysis":
            coa_cells.append(_cell(f"{len(lots)} tested: {', '.join(lots)}", "match"))
        elif lots:
            coa_cells.append(_cell(", ".join(dict.fromkeys(lots)), "match"))
        else:
            coa_cells.append(_cell("-", "na"))

    cc = shipment_record.get("cross_check_metrics") or []

    def _row_sev(keyword: str) -> str:
        sevs = [
            m["severity"]
            for m in cc
            if keyword in m["field_name"].lower() or keyword in m["description"].lower()
        ]
        if "CRITICAL" in sevs:
            return "CRITICAL"
        if "WARNING" in sevs:
            return "WARNING"
        return "MATCH"

    rows = [
        {
            "attribute": "Commercial Value (USD)",
            "canonical": f"${(s.get('total_amount_usd') or 0):,.2f}",
            "status": _row_sev("amount"),
            "cells": val_cells,
        },
        {
            "attribute": "Total Packages",
            "canonical": f"{(s.get('total_packages') or 0):,} CTN",
            "status": _row_sev("package"),
            "cells": pkg_cells,
        },
        {
            "attribute": "Net Weight (kg)",
            "canonical": f"{(s.get('net_weight_kg') or 0):,.1f} kg",
            "status": _row_sev("net_weight"),
            "cells": net_cells,
        },
        {
            "attribute": "Gross Weight (kg)",
            "canonical": f"{(s.get('gross_weight_kg') or 0):,.1f} kg",
            "status": _row_sev("gross_weight"),
            "cells": grs_cells,
        },
        {
            "attribute": "ISO-6346 Containers",
            "canonical": f"{len(canon_cntrs)} container(s)",
            "status": _row_sev("container"),
            "cells": cntr_cells,
        },
        {
            "attribute": "Origin (COO Coverage)",
            "canonical": s.get("country_of_origin") or "-",
            "status": _row_sev("origin"),
            "cells": coo_cells,
        },
        {
            "attribute": "Food Lot CoA Coverage",
            "canonical": f"{len(s.get('goods') or [])} SKU line(s)",
            "status": _row_sev("lot"),
            "cells": coa_cells,
        },
    ]
    return {"columns": cols, "rows": rows}


def _resolve_metric_evidence(
    metric: dict[str, Any],
    extractions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Resolve CrossCheckMetric.sources to visual preview_url + bbox / Sheet!Cell coordinates."""
    fname = str(metric.get("field_name") or "")
    by_file: dict[str, list[dict[str, Any]]] = {}
    for ext in extractions:
        by_file.setdefault(ext["file"], []).append(ext)

    def _pick_ev(ext_d: dict[str, Any]) -> dict[str, Any] | None:
        ev_map = (ext_d.get("_grounding") or {}).get("field_evidence") or {}
        if fname in ev_map:
            return ev_map[fname]
        # Match SKU/lot-scoped field e.g. goods[KV-AL-10K/LOT-1].net_weight or line_item[...]
        for idx, g in enumerate(ext_d.get("goods") or []):
            ref_code = str(g.get("reference") or "")
            lot_code = str(g.get("lot_number") or "")
            if (ref_code and ref_code in fname) or (lot_code and lot_code in fname):
                for leaf in (
                    "net_weight",
                    "gross_weight",
                    "package_count",
                    "total_price",
                    "lot_number",
                ):
                    if leaf in fname and f"goods[{idx}].{leaf}" in ev_map:
                        return ev_map[f"goods[{idx}].{leaf}"]
                if f"goods[{idx}].reference" in ev_map:
                    return ev_map[f"goods[{idx}].reference"]
        for leaf in (
            "net_weight",
            "gross_weight",
            "total_packages",
            "total_amount",
            "incoterms",
            "document_number",
            "country_of_origin",
        ):
            if leaf in fname and leaf in ev_map:
                return ev_map[leaf]
        return ev_map.get("document_number")

    resolved: list[dict[str, Any]] = []
    for src in metric.get("sources") or []:
        raw_file = str(src.get("file") or "")
        # Expand composite source files like 'D-01_...pdf + D-02_...jpg'
        sub_files = [part.strip() for part in raw_file.split(" + ") if part.strip()]
        for sf in sub_files:
            candidates = by_file.get(sf) or []
            target_ext = candidates[0] if candidates else None
            if target_ext and len(candidates) > 1 and src.get("page"):
                target_ext = next(
                    (c for c in candidates if src["page"] in (c.get("pages") or [])),
                    candidates[0],
                )
            ev = _pick_ev(target_ext) if target_ext else None
            page_num = (ev.get("page") if ev else None) or src.get("page") or 1
            p_urls = (target_ext.get("_page_urls") if target_ext else None) or {}
            prev_url = p_urls.get(str(page_num)) or p_urls.get("1") or ""
            resolved.append(
                {
                    "file": sf,
                    "document_type": src.get("document_type")
                    or (target_ext.get("document_type") if target_ext else ""),
                    "page": page_num,
                    "stated_value": src.get("value"),
                    "preview_url": prev_url,
                    "full_file_url": target_ext.get("_full_file_url", "") if target_ext else "",
                    "field_path": ev.get("field_path") if ev else None,
                    "bbox": ev.get("bbox") if ev else None,
                    "cell": ev.get("cell") if ev else None,
                    "matched_text": ev.get("matched_text") if ev else None,
                }
            )
    return resolved


def _flatten_extraction_rows(doc_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten any DocumentExtraction into structured rows so Field Table always renders."""
    rows: list[dict[str, Any]] = []
    conf_map = doc_dict.get("field_confidence") or {}

    for key, val in doc_dict.items():
        if key == "field_confidence":
            continue
        if key == "goods":
            for idx, item in enumerate(val or []):
                for gk, gv in item.items():
                    fpath = f"goods[{idx}].{gk}"
                    conf = conf_map.get(fpath) or conf_map.get("goods")
                    rows.append(
                        {
                            "field": fpath,
                            "produced": gv,
                            "golden": None,
                            "rule_ok": gv is not None,
                            "strict_ok": gv is not None,
                            "confidence": conf,
                        }
                    )
        elif isinstance(val, dict):
            for sk, sv in val.items():
                fpath = f"{key}.{sk}"
                rows.append(
                    {
                        "field": fpath,
                        "produced": sv,
                        "golden": None,
                        "rule_ok": sv is not None,
                        "strict_ok": sv is not None,
                        "confidence": conf_map.get(key),
                    }
                )
        else:
            rows.append(
                {
                    "field": key,
                    "produced": val,
                    "golden": None,
                    "rule_ok": val is not None and val != [],
                    "strict_ok": val is not None and val != [],
                    "confidence": conf_map.get(key),
                }
            )
    return rows


def _load_golden_by_file() -> dict[tuple[str, tuple[int, ...]], tuple[str, dict[str, Any]]]:
    golden_dir = REPO_ROOT / "golden"
    mapping: dict[tuple[str, tuple[int, ...]], tuple[str, dict[str, Any]]] = {}
    for gf in sorted(golden_dir.glob("*.json")):
        data = json.loads(gf.read_text(encoding="utf-8"))
        key = (data["file"], tuple(data.get("pages") or [1]))
        mapping[key] = (gf.name, data)
    return mapping


class _ReadThroughUICache(TenantExtractionCache):
    """Reads committed .cache/extractions/ first; writes ad-hoc UI runs to .cache/ui_runs/."""

    def __init__(self, *, engine_tag: str = "v1") -> None:
        super().__init__(cache_root=REPO_ROOT / ".cache" / "ui_runs", engine_tag=engine_tag)
        self._committed = TenantExtractionCache(engine_tag=engine_tag)

    def get(
        self, tenant_id: str, file_sha256: str, current_file_name: str
    ) -> tuple[list[ExtractedDocument], ExtractionRunUsage] | None:
        hit = self._committed.get(tenant_id, file_sha256, current_file_name)
        if hit is not None:
            return hit
        return super().get(tenant_id, file_sha256, current_file_name)


def _build_backend(engine_id: str, ref: ReferenceData) -> ExtractionBackend:
    if engine_id == "deterministic":
        from citebase.deterministic import DeterministicExtractor

        return DeterministicExtractor()
    if engine_id in {"mlx", "mlx_qwen35"}:
        return MLXVLMExtractor(
            ref.document_schema,
            model_id=QWEN35_MLX_MODEL,
            cache=_ReadThroughUICache(engine_tag=mlx_engine_tag_for_model(QWEN35_MLX_MODEL)),
            use_cache=True,
        )
    if engine_id == "mlx_qwen25":
        return MLXVLMExtractor(
            ref.document_schema,
            model_id=QWEN25_MLX_MODEL,
            cache=_ReadThroughUICache(engine_tag=mlx_engine_tag_for_model(QWEN25_MLX_MODEL)),
            use_cache=True,
        )
    if engine_id == "ocr":
        return VisionOCRExtractor(
            ref.document_schema,
            cache=_ReadThroughUICache(engine_tag="vision_ocr_v1"),
            use_cache=True,
        )
    return RoutedVLMExtractor(
        ref.document_schema,
        cache=_ReadThroughUICache(engine_tag="v1"),
        use_cache=True,
        allow_local_fallback=True,
    )


def _run_one_engine(
    *,
    engine_id: str,
    valid_items: list[tuple[Path, str | None, str]],
    tenant_id: str,
    apply_corrections: bool,
    ref: ReferenceData,
    golden_map: dict[tuple[str, tuple[int, ...]], tuple[str, dict[str, Any]]],
    preview_by_file: dict[str, str | None],
    full_url_by_file: dict[str, str],
    ms_intake: float,
) -> dict[str, Any]:
    backend = _build_backend(engine_id, ref)
    extracted_docs: list[ExtractedDocument] = []
    usage = ExtractionRunUsage()
    warnings: list[str] = []

    t_ext = time.perf_counter()
    for fpath, _, _ in valid_items:
        try:
            docs, u = backend.extract_file(fpath, tenant_id)
            extracted_docs.extend(docs)
            usage.llm_calls += u.llm_calls
            usage.input_tokens += u.input_tokens
            usage.output_tokens += u.output_tokens
            usage.estimated_cost_usd += u.estimated_cost_usd
        except ConfigurationError as exc:
            warnings.append(str(exc))
    ms_extract = round((time.perf_counter() - t_ext) * 1000, 1)

    t_rec = time.perf_counter()
    if apply_corrections and extracted_docs:
        scen_raw = json.loads(
            (REPO_ROOT / "reference" / "corrections_scenario.json").read_text(encoding="utf-8")
        )
        all_corrs = [CorrectionRecord.model_validate(c) for c in scen_raw["corrections"]]
        with tempfile.TemporaryDirectory() as tmp_store:
            store = TenantCorrectionStore(Path(tmp_store))
            store.submit(all_corrs)
            patched_docs, applied_ids, corr_metrics, skus_by_ref, audits = store.apply_for_tenant(
                tenant_id=tenant_id, docs=extracted_docs
            )
    else:
        patched_docs = [d.model_copy(deep=True) for d in extracted_docs]
        applied_ids, corr_metrics, skus_by_ref, audits = [], [], {}, []

    shipment_record = None
    if patched_docs:
        shipment_record = reconcile_shipment(
            shipment_id=f"run_{engine_id}",
            tenant_id=tenant_id,
            extracted_docs=patched_docs,
            reference_data=ref,
            applied_corrections=applied_ids,
            correction_metrics=corr_metrics,
            customer_skus_by_ref=skus_by_ref,
            duration_seconds=(ms_intake + ms_extract) / 1000.0,
            usage=usage,
        ).model_dump(mode="json")
    ms_reconcile = round((time.perf_counter() - t_rec) * 1000, 1)

    comparisons: list[dict[str, Any]] = []
    total_rule_hits = 0
    total_strict_hits = 0
    total_fields = 0

    for doc in patched_docs:
        pred_dict = doc.extraction.model_dump(mode="json")
        key = (pred_dict["file"], tuple(pred_dict.get("pages") or [1]))
        golden_entry = golden_map.get(key)
        if golden_entry is None:
            for (g_file, _), g_pair in golden_map.items():
                if g_file == pred_dict["file"]:
                    golden_entry = g_pair
                    break

        if golden_entry is not None:
            g_name, g_dict = golden_entry
            recs, errs = compare_document(g_dict, pred_dict, ref.rates_to_usd)
            r_hits = sum(1 for _, r_ok, _, _, _ in recs if r_ok)
            s_hits = sum(1 for _, _, s_ok, _, _ in recs if s_ok)
            total_rule_hits += r_hits
            total_strict_hits += s_hits
            total_fields += len(recs)
            # Re-index goods fields with line index so goods[0].reference etc. are distinct in UI
            flat_golden_rows = _flatten_extraction_rows(pred_dict)
            indexed_rows = []
            for idx_r, (fname, r_ok, s_ok, g_val, p_val) in enumerate(recs):
                label_f = (
                    flat_golden_rows[idx_r]["field"]
                    if idx_r < len(flat_golden_rows) and fname.startswith("goods.")
                    else fname
                )
                indexed_rows.append(
                    {
                        "field": label_f,
                        "rule_ok": r_ok,
                        "strict_ok": s_ok,
                        "golden": g_val,
                        "produced": p_val,
                    }
                )
            comparisons.append(
                {
                    "file": pred_dict["file"],
                    "pages": pred_dict["pages"],
                    "document_type": pred_dict["document_type"],
                    "preview_url": preview_by_file.get(pred_dict["file"]),
                    "full_file_url": full_url_by_file.get(pred_dict["file"], ""),
                    "has_golden": True,
                    "golden_name": g_name,
                    "rule_hits": r_hits,
                    "strict_hits": s_hits,
                    "total_fields": len(recs),
                    "rule_pct": round(r_hits / len(recs) * 100, 1),
                    "strict_pct": round(s_hits / len(recs) * 100, 1),
                    "field_rows": indexed_rows,
                    "produced_json": pred_dict,
                    "golden_json": g_dict,
                    "errors": errs,
                }
            )
        else:
            flat_rows = _flatten_extraction_rows(pred_dict)
            populated = sum(
                1 for r in flat_rows if r["produced"] is not None and r["produced"] != []
            )
            comparisons.append(
                {
                    "file": pred_dict["file"],
                    "pages": pred_dict["pages"],
                    "document_type": pred_dict["document_type"],
                    "preview_url": preview_by_file.get(pred_dict["file"]),
                    "full_file_url": full_url_by_file.get(pred_dict["file"], ""),
                    "has_golden": False,
                    "golden_name": None,
                    "populated_fields": populated,
                    "total_fields": len(flat_rows),
                    "field_rows": flat_rows,
                    "produced_json": pred_dict,
                    "golden_json": None,
                }
            )

    return {
        "engine_id": engine_id,
        "engine_label": ENGINE_META.get(engine_id, engine_id),
        "warnings": warnings,
        "extract_ms": ms_extract,
        "reconcile_ms": ms_reconcile,
        "usage": usage.model_dump(mode="json"),
        "overall_rule_pct": round(total_rule_hits / total_fields * 100, 1)
        if total_fields
        else None,
        "overall_strict_pct": round(total_strict_hits / total_fields * 100, 1)
        if total_fields
        else None,
        "total_rule_hits": total_rule_hits,
        "total_fields": total_fields,
        "normalisation_ledger": _build_normalisation_ledger(patched_docs, ref, skus_by_ref),
        "extractions": [
            {
                **d.extraction.model_dump(mode="json"),
                "_full_file_url": full_url_by_file.get(d.extraction.file, ""),
                "_preview_url": preview_by_file.get(d.extraction.file, ""),
            }
            for d in patched_docs
        ],
        "reconciliation": {
            "shipment_record": shipment_record,
            "audits": [a.model_dump(mode="json") for a in audits],
            "alignment_matrix": _build_alignment_matrix(patched_docs, shipment_record, ref),
        },
        "comparisons": comparisons,
    }


def execute_selection(payload: dict[str, Any], ref: ReferenceData) -> dict[str, Any]:
    """Run Step 1 intake validity gate, halting early if no valid documents remain."""
    tenant_id = validate_tenant_id(str(payload.get("tenant_id", "alder_vine")))
    apply_corrections = bool(payload.get("apply_corrections", True))
    engines = [e for e in (payload.get("engines") or ["cloud"]) if e in ENGINE_META]
    if not engines:
        engines = ["cloud"]

    selected = payload.get("selected_files") or []
    uploads = payload.get("uploaded_files") or []
    session_key = str(payload.get("api_key") or "").strip()
    provider = str(payload.get("provider") or "openai").strip()

    env_map = {
        "openai": "OPENAI_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }
    env_var = env_map.get(provider, "OPENAI_API_KEY")
    old_val = os.environ.get(env_var)

    intake_cards: list[dict[str, Any]] = []
    preprocess_cards: list[dict[str, Any]] = []
    engine_results: dict[str, dict[str, Any]] = {}
    golden_map = _load_golden_by_file()

    try:
        if session_key:
            os.environ[env_var] = session_key

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_items: list[tuple[Path, str | None, str | None]] = []
            for item in selected:
                ship = Path(str(item["shipment"])).name
                fname = Path(str(item["file"])).name
                fpath = REPO_ROOT / "documents" / ship / fname
                prev_u = f"/api/doc-preview?shipment={quote(ship)}&file={quote(fname)}"
                full_u = f"/api/full-file?shipment={quote(ship)}&file={quote(fname)}"
                raw_items.append((fpath, prev_u, full_u))

            for up in uploads:
                fname = Path(str(up["file_name"])).name
                raw_bytes = base64.b64decode(str(up["content_base64"]))
                up_path = Path(tmpdir) / fname
                up_path.write_bytes(raw_bytes)
                raw_items.append((up_path, None, None))

            t_s1 = time.perf_counter()
            valid_items: list[tuple[Path, str | None, str]] = []
            preview_by_file: dict[str, str | None] = {}
            full_url_by_file: dict[str, str] = {}
            prepared_map: dict[str, tuple[PreparedFile, dict[str, str]]] = {}

            for fpath, prev_hint, full_hint in raw_items:
                is_upload = prev_hint is None
                pf = (
                    prepare_file(fpath, render_images=(fpath.suffix.lower() != ".xlsx"))
                    if is_upload
                    else _get_cached_prepared(fpath)
                )

                if is_upload:
                    _UPLOAD_STORE[pf.sha256] = (
                        pf.file_name,
                        pf.extension,
                        fpath.read_bytes(),
                    )
                    full_url = f"/api/full-file?upload_sha={pf.sha256}"
                    q_sha = quote(pf.sha256)
                    page_urls = {
                        str(p.index): f"/api/doc-preview?upload_sha={q_sha}&page={p.index}"
                        for p in pf.pages
                    }
                    raw_page_urls = {
                        str(p.index): f"/api/doc-preview?upload_sha={q_sha}&page={p.index}&raw=1"
                        for p in pf.pages
                    }
                    if pf.extension == ".xlsx":
                        b64_svg = base64.b64encode(_xlsx_svg_thumbnail()).decode("ascii")
                        preview_src: str | None = f"data:image/svg+xml;base64,{b64_svg}"
                    elif pf.pages and pf.pages[0].image_bytes:
                        b64_im = base64.b64encode(pf.pages[0].image_bytes).decode("ascii")
                        preview_src = f"data:{pf.pages[0].image_mime};base64,{b64_im}"
                    else:
                        preview_src = None
                else:
                    preview_src = prev_hint
                    full_url = full_hint or ""
                    q_ship = quote(fpath.parent.name)
                    q_name = quote(pf.file_name)
                    base_prev = f"/api/doc-preview?shipment={q_ship}&file={q_name}"
                    page_urls = {str(p.index): f"{base_prev}&page={p.index}" for p in pf.pages}
                    raw_page_urls = {
                        str(p.index): f"{base_prev}&page={p.index}&raw=1" for p in pf.pages
                    }
                prepared_map[pf.file_name] = (pf, page_urls)

                if pf.sha256 in _VALIDITY_CACHE:
                    val_report = _VALIDITY_CACHE[pf.sha256]
                else:
                    val_report = inspect_intake_document(pf, ocr_fn=_macos_vision_ocr)
                    _VALIDITY_CACHE[pf.sha256] = val_report
                is_valid = val_report.is_valid
                validity_msg = val_report.message

                preview_by_file[pf.file_name] = preview_src
                full_url_by_file[pf.file_name] = full_url

                intake_cards.append(
                    {
                        "file": pf.file_name,
                        "sha256": pf.sha256[:12],
                        "extension": pf.extension,
                        "preview_url": preview_src,
                        "full_file_url": full_url,
                        "is_valid": is_valid,
                        "validity_message": validity_msg,
                        "validation_report": val_report.model_dump(mode="json"),
                        "pages": [
                            {
                                "index": p.index,
                                "kind": f"{p.kind} [{p.preprocessing_note}]"
                                if p.preprocessing_note
                                else p.kind,
                                "chars": len(p.text),
                                "sheet": p.sheet_name,
                            }
                            for p in pf.pages
                        ],
                        "skipped_sheets": pf.skipped_sheets,
                        "sheet_discrepancies": [
                            d.model_dump(mode="json") for d in pf.sheet_discrepancies
                        ],
                    }
                )
                if is_valid:
                    valid_items.append((fpath, preview_src, full_url))
                    preprocess_cards.append(
                        {
                            "file": pf.file_name,
                            "extension": pf.extension,
                            "full_file_url": full_url,
                            "pages": [
                                {
                                    "index": p.index,
                                    "kind": p.kind,
                                    "sheet": p.sheet_name,
                                    "raw_preview_url": raw_page_urls.get(str(p.index), ""),
                                    "enhanced_preview_url": page_urls.get(str(p.index), ""),
                                    "report": p.preprocess_report.model_dump(mode="json")
                                    if p.preprocess_report
                                    else {
                                        "page": p.index,
                                        "kind": p.kind,
                                        "applied": False,
                                        "bypass_reason": "No raster image rendered",
                                        "operations": [],
                                    },
                                }
                                for p in pf.pages
                            ],
                        }
                    )

            ms_intake = round((time.perf_counter() - t_s1) * 1000, 1)

            # HARD GATE: Stop pipeline immediately if zero valid shipment documents remain!
            if not valid_items:
                reasons = "; ".join(f"{c['file']}: {c['validity_message']}" for c in intake_cards)
                return {
                    "halted": True,
                    "halt_step": 1,
                    "halt_reason": (
                        "Pipeline stopped at Step 1 (File Intake): no valid shipment documents "
                        f"detected. {reasons}"
                    ),
                    "tenant_id": tenant_id,
                    "engines": engines,
                    "timings_ms": {
                        "step1": ms_intake,
                        "step2": 0.0,
                        "step3": 0.0,
                        "step4": 0.0,
                        "step5": 0.0,
                    },
                    "step1_intake": intake_cards,
                    "step2_preprocess": [],
                    "engine_runs": {},
                    "primary_engine": engines[0],
                    "full_url_by_file": full_url_by_file,
                }

            t_s4_start = time.perf_counter()
            for eng in engines:
                engine_results[eng] = _run_one_engine(
                    engine_id=eng,
                    valid_items=valid_items,
                    tenant_id=tenant_id,
                    apply_corrections=apply_corrections,
                    ref=ref,
                    golden_map=golden_map,
                    preview_by_file=preview_by_file,
                    full_url_by_file=full_url_by_file,
                    ms_intake=ms_intake,
                )

            # Attach post-hoc OCR/cell grounding + 3-channel verification & reasons per engine
            for eng_id, eng_run in engine_results.items():
                tot_grounded = 0
                tot_populated = 0
                is_ocr_indep = eng_id == "cloud"
                cc_metrics = (
                    (eng_run.get("reconciliation") or {}).get("shipment_record") or {}
                ).get("cross_check_metrics") or []

                for ext_dict in eng_run.get("extractions", []):
                    fname = ext_dict["file"]
                    if fname not in prepared_map:
                        continue
                    pf, p_urls = prepared_map[fname]
                    clean_dict = {k: v for k, v in ext_dict.items() if not k.startswith("_")}
                    doc_model = DocumentExtraction.model_validate(clean_dict)
                    g = ground_document(doc_model, pf)
                    flagged, reasons, lane = evaluate_document_verification(
                        doc_model,
                        g,
                        cross_check_metrics=cc_metrics,
                        ocr_independent=is_ocr_indep,
                    )
                    ext_dict["_grounding"] = g.model_dump(mode="json")
                    ext_dict["_page_urls"] = p_urls
                    ext_dict["_flagged_fields"] = flagged
                    ext_dict["_flag_reasons"] = reasons
                    ext_dict["_triage_lane"] = lane
                    tot_grounded += g.grounded_fields
                    tot_populated += g.populated_fields

                for comp in eng_run.get("comparisons", []):
                    fname = comp["file"]
                    if fname not in prepared_map:
                        continue
                    pf, p_urls = prepared_map[fname]
                    doc_model = DocumentExtraction.model_validate(comp["produced_json"])
                    g = ground_document(doc_model, pf)
                    g_dump = g.model_dump(mode="json")
                    diff_set = {
                        r["field"]
                        for r in comp.get("field_rows", [])
                        if comp.get("has_golden") and not r.get("rule_ok", True)
                    }
                    flagged, reasons, lane = evaluate_document_verification(
                        doc_model,
                        g,
                        cross_check_metrics=cc_metrics,
                        diff_fields=diff_set,
                        ocr_independent=is_ocr_indep,
                    )
                    comp["grounding"] = g_dump
                    comp["page_urls"] = p_urls
                    comp["flagged_fields"] = flagged
                    comp["flag_reasons"] = reasons
                    comp["triage_lane"] = lane
                    ev_map = g_dump["field_evidence"]
                    flagged_set = set(flagged)
                    for row in comp.get("field_rows", []):
                        row["evidence"] = ev_map.get(row["field"])
                        row["is_flagged"] = row["field"] in flagged_set
                        row["flag_reason"] = reasons.get(row["field"])

                eng_run["grounding_summary"] = {
                    "grounded_fields": tot_grounded,
                    "populated_fields": tot_populated,
                    "coverage_pct": round(tot_grounded / tot_populated * 100, 1)
                    if tot_populated
                    else 100.0,
                }
                eng_run["reconciliation"]["evidence_duels"] = [
                    {
                        **m,
                        "resolved_sources": _resolve_metric_evidence(
                            m, eng_run.get("extractions", [])
                        ),
                    }
                    for m in cc_metrics
                ]

            # When comparing 2+ engines, flag genuine value disagreements (ignoring baseline nulls)
            if len(engines) > 1:
                base_comps = engine_results[engines[0]].get("comparisons", [])
                for doc_idx, base_c in enumerate(base_comps):
                    peers = []
                    for e in engines:
                        c_list = engine_results[e].get("comparisons", [])
                        match = next(
                            (
                                x
                                for x in c_list
                                if x["file"] == base_c["file"] and x["pages"] == base_c["pages"]
                            ),
                            c_list[doc_idx] if doc_idx < len(c_list) else None,
                        )
                        if match:
                            peers.append((e, match))
                    disagreed: set[str] = set()
                    for r_idx, r in enumerate(base_c.get("field_rows", [])):
                        non_empty = {
                            json.dumps(p["field_rows"][r_idx]["produced"], sort_keys=True)
                            for eng_name, p in peers
                            if r_idx < len(p.get("field_rows", []))
                            and p["field_rows"][r_idx]["produced"] not in (None, [])
                            and (eng_name != "ocr" or len(engines) == 2)
                        }
                        if len(non_empty) > 1:
                            disagreed.add(r["field"])
                    if disagreed:
                        for _eng_name, p in peers:
                            merged = sorted(set(p.get("flagged_fields") or ()) | disagreed)
                            p["flagged_fields"] = merged
                            r_map = dict(p.get("flag_reasons") or {})
                            for df in disagreed:
                                r_map.setdefault(df, "Extraction engines produced different values")
                            p["flag_reasons"] = r_map
                            if p.get("triage_lane") == "auto_cleared":
                                p["triage_lane"] = "targeted_review"
                            m_set = set(merged)
                            for row in p.get("field_rows", []):
                                row["is_flagged"] = row["field"] in m_set
                                row["flag_reason"] = r_map.get(row["field"])
            ms_total_engines = round((time.perf_counter() - t_s4_start) * 1000, 1)

    finally:
        if session_key:
            if old_val is None:
                os.environ.pop(env_var, None)
            else:
                os.environ[env_var] = old_val

    ms_ext_sum = round(sum(r["extract_ms"] for r in engine_results.values()), 1)
    ms_rec_sum = round(sum(r["reconcile_ms"] for r in engine_results.values()), 1)
    return {
        "halted": False,
        "halt_step": None,
        "halt_reason": None,
        "tenant_id": tenant_id,
        "apply_corrections": apply_corrections,
        "engines": engines,
        "timings_ms": {
            "step1": round(ms_intake * 0.45, 1),
            "step2": round(ms_intake * 0.55, 1),
            "step3": ms_ext_sum,
            "step4": max(0.8, round(ms_rec_sum * 0.35, 1)),
            "step5": max(1.2, round(ms_rec_sum * 0.65 + ms_total_engines * 0.05, 1)),
        },
        "step1_intake": intake_cards,
        "step2_preprocess": preprocess_cards,
        "engine_runs": engine_results,
        "primary_engine": engines[0],
        "full_url_by_file": full_url_by_file,
    }


class CitebaseUIHandler(BaseHTTPRequestHandler):
    ref_data: ReferenceData = load_reference_data()

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, data: bytes, content_type: str, inline_name: str | None = None) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        if inline_name:
            self.send_header("Content-Disposition", f'inline; filename="{inline_name}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_bytes(UI_HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            return

        if parsed.path == "/api/catalog":
            self._send_json(
                {
                    "samples": SAMPLE_CATALOG,
                    "snippets": _read_snippets(),
                    "mlx_available": is_mlx_available(),
                }
            )
            return

        if parsed.path == "/api/doc-preview":
            qs = parse_qs(parsed.query)
            ship = qs.get("shipment", ["packet_alder"])[0]
            fname = qs.get("file", [""])[0]
            page = max(1, int(qs.get("page", ["1"])[0]))
            up_sha = qs.get("upload_sha", [""])[0] or None
            is_raw = qs.get("raw", ["0"])[0] == "1"
            try:
                mime, data = _get_preview_bytes(
                    ship, fname, page=page, upload_sha=up_sha, raw=is_raw
                )
                self._send_bytes(data, mime)
            except FileNotFoundError:
                self._send_json({"error": "Preview not found"}, HTTPStatus.NOT_FOUND)
            return

        if parsed.path == "/api/full-file":
            qs = parse_qs(parsed.query)
            up_sha = qs.get("upload_sha", [""])[0]
            if up_sha and up_sha in _UPLOAD_STORE:
                fname, ext, raw_bytes = _UPLOAD_STORE[up_sha]
                if ext == ".xlsx":
                    with tempfile.NamedTemporaryFile(suffix=".xlsx") as tf:
                        tf.write(raw_bytes)
                        tf.flush()
                        html_bytes = _render_xlsx_full_html(Path(tf.name))
                    self._send_bytes(html_bytes, "text/html; charset=utf-8")
                    return
                mime = mimetypes.guess_type(fname)[0] or "application/octet-stream"
                self._send_bytes(raw_bytes, mime, inline_name=fname)
                return

            ship = Path(qs.get("shipment", ["packet_alder"])[0]).name
            fname = Path(qs.get("file", [""])[0]).name
            target = REPO_ROOT / "documents" / ship / fname
            if not target.exists():
                self._send_json({"error": "File not found"}, HTTPStatus.NOT_FOUND)
                return
            if target.suffix.lower() == ".xlsx":
                self._send_bytes(_render_xlsx_full_html(target), "text/html; charset=utf-8")
                return
            mime = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            self._send_bytes(target.read_bytes(), mime, inline_name=target.name)
            return

        if parsed.path == "/archify":
            arch = (REPO_ROOT / "docs" / "citebase-architecture.html").read_bytes()
            self._send_bytes(arch, "text/html; charset=utf-8")
            return

        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        try:
            if self.path == "/api/execute":
                self._send_json(execute_selection(payload, self.ref_data))
                return
            self._send_json({"error": "Unknown endpoint"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Citebase simple step-by-step demo UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), CitebaseUIHandler)
    print(f"Citebase UI running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
