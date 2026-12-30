"""Decoupled OCR-anchored bounding-box and Excel Sheet!Cell provenance (EMNLP 2026 / MUHA 2026)."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from citebase.config import REPO_ROOT
from citebase.intake import PreparedFile
from citebase.local_extractors import _VISION_LOCK
from citebase.models import DocumentExtraction
from citebase.normalise import parse_date_iso, parse_local_number, strip_accents

GROUNDING_CACHE_DIR = REPO_ROOT / ".cache" / "ui_runs" / "grounding_spans"
_SPAN_MEM_CACHE: dict[tuple[str, int], list[OCRSpan]] = {}


class BoundingBox(BaseModel):
    """Normalised top-left [0..1] page coordinates suitable for HTML/SVG overlays."""

    model_config = ConfigDict(extra="forbid")

    x: float
    y: float
    w: float
    h: float

    @property
    def center_y(self) -> float:
        return self.y + self.h * 0.5


class OCRSpan(BaseModel):
    """One word/line text observation with top-left normalised bounding box."""

    model_config = ConfigDict(extra="forbid")

    page: int
    text: str
    confidence: float
    bbox: BoundingBox


class FieldEvidence(BaseModel):
    """Spatial or cell-level source evidence for one extracted field."""

    model_config = ConfigDict(extra="forbid")

    field_path: str
    page: int
    bbox: BoundingBox | None = None
    cell: str | None = None
    matched_text: str | None = None
    confidence: float | None = None
    is_inferred: bool = False


class DocumentGrounding(BaseModel):
    """Post-hoc visual/cell grounding sidecar for one DocumentExtraction."""

    model_config = ConfigDict(extra="forbid")

    file: str
    pages: list[int]
    document_type: str
    document_number: str | None = None
    populated_fields: int
    grounded_fields: int
    grounding_coverage: float
    field_evidence: dict[str, FieldEvidence] = Field(default_factory=dict)


class _CGRect(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("w", ctypes.c_double),
        ("h", ctypes.c_double),
    ]


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, val))


def extract_ocr_spans(
    image_bytes: bytes,
    *,
    page: int,
    file_sha256: str | None = None,
) -> list[OCRSpan]:
    """Extract text observations with top-left normalised [0..1] bounding boxes via macOS Vision."""
    _ = file_sha256
    img_digest = hashlib.sha256(image_bytes).hexdigest()[:24]
    cache_key = (img_digest, page)
    if cache_key in _SPAN_MEM_CACHE:
        return _SPAN_MEM_CACHE[cache_key]

    disk_path = GROUNDING_CACHE_DIR / f"{img_digest}_p{page}.json"
    if disk_path.exists():
        raw = json.loads(disk_path.read_text(encoding="utf-8"))
        spans = [OCRSpan.model_validate(item) for item in raw]
        _SPAN_MEM_CACHE[cache_key] = spans
        return spans

    with _VISION_LOCK:
        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
        ctypes.cdll.LoadLibrary("/System/Library/Frameworks/ImageIO.framework/ImageIO")
        ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Vision.framework/Vision")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]

        def msg(obj: Any, sel: str, argtypes: list[Any], restype: Any, *args: Any) -> Any:
            fn = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(
                ("objc_msgSend", objc)
            )
            return fn(obj, objc.sel_registerName(sel.encode()), *args)

        ns_data = msg(
            objc.objc_getClass(b"NSData"),
            "dataWithBytes:length:",
            [ctypes.c_char_p, ctypes.c_ulong],
            ctypes.c_void_p,
            image_bytes,
            len(image_bytes),
        )
        empty_dict = msg(objc.objc_getClass(b"NSDictionary"), "dictionary", [], ctypes.c_void_p)
        handler_cls = objc.objc_getClass(b"VNImageRequestHandler")
        handler = msg(
            msg(handler_cls, "alloc", [], ctypes.c_void_p),
            "initWithData:options:",
            [ctypes.c_void_p, ctypes.c_void_p],
            ctypes.c_void_p,
            ns_data,
            empty_dict,
        )
        req_cls = objc.objc_getClass(b"VNRecognizeTextRequest")
        req = msg(msg(req_cls, "alloc", [], ctypes.c_void_p), "init", [], ctypes.c_void_p)
        msg(req, "setRecognitionLevel:", [ctypes.c_long], None, 0)
        arr = msg(
            objc.objc_getClass(b"NSArray"),
            "arrayWithObject:",
            [ctypes.c_void_p],
            ctypes.c_void_p,
            req,
        )
        err = ctypes.c_void_p(0)
        msg(
            handler,
            "performRequests:error:",
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)],
            ctypes.c_bool,
            arr,
            ctypes.byref(err),
        )
        results = msg(req, "results", [], ctypes.c_void_p)
        count = msg(results, "count", [], ctypes.c_ulong)
        spans: list[OCRSpan] = []
        for idx in range(count):
            obs = msg(results, "objectAtIndex:", [ctypes.c_ulong], ctypes.c_void_p, idx)
            rect = msg(obs, "boundingBox", [], _CGRect)
            cands = msg(obs, "topCandidates:", [ctypes.c_ulong], ctypes.c_void_p, 1)
            if msg(cands, "count", [], ctypes.c_ulong) > 0:
                top = msg(cands, "objectAtIndex:", [ctypes.c_ulong], ctypes.c_void_p, 0)
                conf = float(msg(top, "confidence", [], ctypes.c_float))
                s_ptr = msg(top, "string", [], ctypes.c_void_p)
                cstr = msg(s_ptr, "UTF8String", [], ctypes.c_char_p)
                text = cstr.decode("utf-8", "replace").strip()
                if not text:
                    continue
                x = _clamp01(rect.x)
                y = _clamp01(1.0 - (rect.y + rect.h))
                w = _clamp01(min(rect.w, 1.0 - x))
                h = _clamp01(min(rect.h, 1.0 - y))
                spans.append(
                    OCRSpan(
                        page=page,
                        text=text,
                        confidence=round(conf, 3),
                        bbox=BoundingBox(
                            x=round(x, 4),
                            y=round(y, 4),
                            w=round(w, 4),
                            h=round(h, 4),
                        ),
                    )
                )

    spans.sort(key=lambda s: (round(s.bbox.y, 2), s.bbox.x))
    _SPAN_MEM_CACHE[cache_key] = spans
    GROUNDING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    disk_path.write_text(
        json.dumps([s.model_dump(mode="json") for s in spans], ensure_ascii=False),
        encoding="utf-8",
    )
    return spans


def _enclosing_bbox(spans: list[OCRSpan]) -> BoundingBox:
    min_x = min(s.bbox.x for s in spans)
    min_y = min(s.bbox.y for s in spans)
    max_r = max(s.bbox.x + s.bbox.w for s in spans)
    max_b = max(s.bbox.y + s.bbox.h for s in spans)
    return BoundingBox(
        x=round(min_x, 4),
        y=round(min_y, 4),
        w=round(max_r - min_x, 4),
        h=round(max_b - min_y, 4),
    )


def _compact_code(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", strip_accents(s.upper()))


def _ocr_code_norm(s: str) -> str:
    """Normalise common 1-char OCR confusions (I->1, O->0, S->5) in code tails."""
    c = _compact_code(s)
    if len(c) >= 6 and c[0].isalpha():
        m = re.match(r"^([A-Z]+)(.*)$", c)
        if m:
            prefix, tail = m.groups()
            trans = str.maketrans({"I": "1", "L": "1", "O": "0", "S": "5", "B": "8"})
            return prefix + tail.translate(trans)
    return c


def _numbers_in_text(text: str) -> list[float]:
    """Extract plausible numeric interpretations from an OCR span (FR/US/stamped/skewed)."""
    nums: list[float] = []
    for m in re.finditer(r"(?<![A-Za-z0-9])[.]?\d(?:[\d\s.,]*\d)?(?![A-Za-z0-9])", text):
        raw = m.group(0).strip()
        if raw.startswith(".") and raw[1:].isdigit():
            nums.append(float(raw[1:]))
        with contextlib.suppress(ValueError):
            nums.append(parse_local_number(raw))
        dot_parts = raw.replace(" ", "").split(".")
        if len(dot_parts) == 2 and len(dot_parts[1]) == 3 and dot_parts[0].isdigit():
            if dot_parts[1] == "000":
                nums.append(float(dot_parts[0]))
            else:
                nums.append(float(dot_parts[0] + dot_parts[1]))
        elif len(dot_parts) == 3 and dot_parts[2] == "000" and dot_parts[0].isdigit():
            nums.append(float(dot_parts[0] + dot_parts[1]))
    return nums


def _match_number_span(
    target: float,
    spans: list[OCRSpan],
    *,
    anchor_y: float | None = None,
    anchor_x: float | None = None,
    prefer_bottom: bool = False,
) -> OCRSpan | None:
    candidates: list[tuple[float, OCRSpan]] = []
    for sp in spans:
        vals = _numbers_in_text(sp.text)
        if any(abs(v - target) <= max(1e-3, abs(target) * 1e-5) for v in vals):
            if anchor_y is not None:
                score = abs(sp.bbox.center_y - anchor_y)
                if anchor_x is not None:
                    score += 0.15 * abs(sp.bbox.x - anchor_x)
            elif prefer_bottom:
                score = 1.0 - sp.bbox.center_y
            else:
                score = sp.bbox.center_y
            candidates.append((score, sp))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return candidates[0][1]


def _match_code_span(
    code: str,
    spans: list[OCRSpan],
    *,
    anchor_y: float | None = None,
    exclude_ids: set[int] | None = None,
) -> OCRSpan | None:
    raw_compact = _compact_code(code)
    target = _ocr_code_norm(code)
    if len(target) < 2:
        return None
    is_short = len(raw_compact) <= 4
    short_pat = (
        re.compile(rf"(?<![A-Za-z]){re.escape(raw_compact)}(?![A-Za-z])") if is_short else None
    )
    hits: list[tuple[float, OCRSpan]] = []
    for sp in spans:
        if exclude_ids and id(sp) in exclude_ids:
            continue
        if short_pat is not None:
            up_ascii = strip_accents(sp.text.upper())
            if not short_pat.search(up_ascii):
                continue
        else:
            sp_norm = _ocr_code_norm(sp.text)
            sp_sku_fix = sp_norm.replace("SK", "5K")
            if target not in sp_norm and target not in sp_sku_fix:
                continue
        dist = abs(sp.bbox.center_y - anchor_y) if anchor_y is not None else sp.bbox.center_y
        hits.append((dist, sp))
    if not hits:
        return None
    hits.sort(key=lambda pair: pair[0])
    return hits[0][1]


def _match_date_span(iso_date: str, spans: list[OCRSpan]) -> OCRSpan | None:
    patterns = (
        r"\d{1,2}[/.-]\d{1,2}[/.-]\d{4}",
        r"\d{4}-\d{2}-\d{2}",
        r"\d{1,2}\s+[A-Za-z.]{3,9}\s+\d{4}",
    )
    for sp in spans:
        for pat in patterns:
            for m in re.finditer(pat, sp.text):
                try:
                    if parse_date_iso(m.group(0)) == iso_date:
                        return sp
                except ValueError:
                    continue
    return None


def _match_text_spans(
    target_text: str,
    spans: list[OCRSpan],
    *,
    anchor_y: float | None = None,
    multi_line: bool = False,
) -> list[OCRSpan]:
    tokens = [
        t
        for t in re.split(r"[^a-z0-9]+", strip_accents(target_text.lower()))
        if len(t) >= 3 and t not in {"the", "and", "des", "sur", "les", "une"}
    ]
    if not tokens:
        return []

    scored: list[tuple[float, OCRSpan]] = []
    for sp in spans:
        sp_clean = strip_accents(sp.text.lower())
        matched = sum(1 for tok in tokens if tok in sp_clean)
        if matched == 0:
            continue
        ratio = matched / len(tokens)
        y_pen = abs(sp.bbox.center_y - anchor_y) * 0.5 if anchor_y is not None else 0.0
        scored.append((ratio - y_pen, sp))

    if not scored:
        return []
    scored.sort(key=lambda pair: pair[0], reverse=True)
    best = scored[0][1]
    if not multi_line:
        return [best]

    cluster = [
        sp
        for _, sp in scored
        if abs(sp.bbox.center_y - best.bbox.center_y) <= 0.065
        and abs(sp.bbox.x - best.bbox.x) <= 0.25
    ]
    return cluster[:4] if cluster else [best]


_COUNTRY_SYNONYMS: dict[str, str] = {
    "TN": "Tunisia Tunisie",
    "US": "USA United States",
}

_UNIT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "CTN": ("CTNS", "CTN", "CARTONS", "CARTON"),
    "PALLET": ("PALLETS", "PALLET", "PAL"),
    "KG": ("KGS", "KG"),
    "LB": ("LBS", "LB"),
}


def _match_unit_or_pkg_span(
    symbol: str,
    spans: list[OCRSpan],
    *,
    anchor_y: float | None = None,
) -> OCRSpan | None:
    terms = _UNIT_SYNONYMS.get(symbol.upper(), (symbol.upper(),))
    hits: list[tuple[float, OCRSpan]] = []
    for sp in spans:
        up = strip_accents(sp.text.upper())
        if any(re.search(rf"(?<![A-Z]){re.escape(t)}(?![A-Z])", up) for t in terms):
            dist = abs(sp.bbox.center_y - anchor_y) if anchor_y is not None else sp.bbox.center_y
            hits.append((dist, sp))
    if not hits:
        return None
    hits.sort(key=lambda pair: pair[0])
    return hits[0][1]


def _make_span_evidence(
    field_path: str, spans: list[OCRSpan], *, is_inferred: bool = False
) -> FieldEvidence:
    box = spans[0].bbox if len(spans) == 1 else _enclosing_bbox(spans)
    avg_conf = round(sum(s.confidence for s in spans) / len(spans), 3)
    joined = " | ".join(s.text for s in spans)
    return FieldEvidence(
        field_path=field_path,
        page=spans[0].page,
        bbox=box,
        matched_text=joined[:140],
        confidence=avg_conf,
        is_inferred=is_inferred,
    )


def _count_populated_fields(ext: DocumentExtraction) -> int:
    data = ext.model_dump(mode="json")
    count = 0
    for k, v in data.items():
        if k in {"file", "pages", "document_type", "missing_fields", "field_confidence"}:
            continue
        if k == "goods":
            for item in v or []:
                count += sum(1 for gv in item.values() if gv is not None)
        elif isinstance(v, dict):
            count += sum(1 for sv in v.values() if sv is not None)
        elif v is not None and v != []:
            count += 1
    return count


def ground_document(extraction: DocumentExtraction, prepared: PreparedFile) -> DocumentGrounding:
    """Attach OCR bounding boxes (PDF/JPG/PNG) or Sheet!Cell provenance (.xlsx) to an extraction."""
    populated = _count_populated_fields(extraction)
    if prepared.extension == ".xlsx":
        ev = _ground_xlsx(extraction, prepared)
    else:
        ev = _ground_visual(extraction, prepared)
    cov = round(len(ev) / populated, 3) if populated > 0 else 1.0
    return DocumentGrounding(
        file=extraction.file,
        pages=extraction.pages,
        document_type=extraction.document_type,
        document_number=extraction.document_number,
        populated_fields=populated,
        grounded_fields=len(ev),
        grounding_coverage=min(1.0, cov),
        field_evidence=ev,
    )


_CLEAN_NUM_LABEL_RE = re.compile(
    r"\b(?:KG|KGS|LB|LBS|MT|CTN|CTNS|CARTONS?|PALLETS?|PCS|USD|EUR|AED|"
    r"NET|GROSS|WEIGHT|POIDS|BRUT|TOTAL|PACKAGES|COLIS)\b",
    re.IGNORECASE,
)


def _line_math_note(g: Any) -> str | None:
    """One-way algebraic check: return proof string if qty/pcs/wt * unit_price == total_price."""
    if g.unit_price is None or g.total_price is None:
        return None
    for q_label, q_val in (
        ("pkg", g.package_count),
        ("pcs", g.quantity_pieces),
        ("wt", g.net_weight),
    ):
        if (
            q_val is not None
            and abs(float(q_val) * float(g.unit_price) - float(g.total_price)) <= 0.02
        ):
            _ = q_label
            return f"line math ({q_val:g} × {g.unit_price:g} = {g.total_price:,.2f}) supports value"
    return None


def _get_field_val(ext: DocumentExtraction, fpath: str) -> Any:
    m_good = re.fullmatch(r"goods\[(\d+)\]\.(\w+)", fpath)
    if m_good:
        idx = int(m_good.group(1))
        return getattr(ext.goods[idx], m_good.group(2), None) if idx < len(ext.goods) else None
    if "." in fpath:
        p_key, s_key = fpath.split(".", 1)
        obj = getattr(ext, p_key, None)
        return getattr(obj, s_key, None) if obj is not None else None
    return getattr(ext, fpath, None)


def _check_vlm_ocr_divergence(fpath: str, val: Any, ev: FieldEvidence) -> str | None:
    """Return a plain-English reason only when OCR text and extracted value genuinely diverge."""
    if ev.cell is not None or ev.is_inferred or val is None:
        return None
    mtxt = ev.matched_text or ""

    # 1. Numeric fields: check if OCR span was occluded or has corrupted letters (e.g. '12700 t')
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if ev.confidence == 0.0 or mtxt.startswith("[occluded"):
            return "Partially obscured in scan (OCR missed stamped/handwritten digits)"
        stripped = _CLEAN_NUM_LABEL_RE.sub("", strip_accents(mtxt))
        stripped = re.sub(r"[:=()€$£|/\-]+", " ", stripped).strip()
        # Any leftover alphabetic letters next to digits indicate stamp/scan glyph corruption
        if re.search(r"[A-Za-z]", stripped):
            return f"Partially obscured in scan (OCR read {mtxt!r})"
        try:
            parsed = parse_local_number(stripped)
            if abs(parsed - float(val)) <= max(1e-2, abs(float(val)) * 1e-4):
                return None
        except ValueError:
            pass
        if ev.confidence is not None and ev.confidence < 0.85:
            return f"Low OCR numeric clarity (OCR read {mtxt!r})"
        return None

    # 2. Code / identifier fields: check exact compact alphanumeric inclusion (before fuzzy S/5)
    leaf = fpath.split(".")[-1]
    if leaf in {
        "document_number",
        "mbl_number",
        "voyage_number",
        "incoterms",
        "currency",
        "reference",
        "lot_number",
        "hs_code",
        "container_number",
        "invoice_numbers",
        "purchase_order_numbers",
        "container_numbers",
    }:
        items = val if isinstance(val, list) else [val]
        comp_ocr = _compact_code(mtxt)
        for item in items:
            c_item = _compact_code(str(item))
            if c_item and c_item not in comp_ocr:
                return f"1-char OCR/VLM glyph divergence (OCR read {mtxt!r} vs {item!r})"
        return None

    return None


def evaluate_document_verification(
    extraction: DocumentExtraction,
    grounding: DocumentGrounding,
    *,
    cross_check_metrics: list[dict[str, Any]] | None = None,
    diff_fields: set[str] | None = None,
    ocr_independent: bool = True,
) -> tuple[list[str], dict[str, str], str]:
    """Safe generalizable 3-channel verification returning (flagged_fields, flag_reasons, lane)."""
    reasons: dict[str, str] = {}
    ev_map = grounding.field_evidence

    for df in diff_fields or ():
        reasons[df] = "Differs from golden reference or peer extraction engine"

    # Channel 1: Cross-modal VLM <-> OCR character divergence (replaces raw dictionary score)
    for fpath, ev in ev_map.items():
        val = _get_field_val(extraction, fpath)
        div_reason = _check_vlm_ocr_divergence(fpath, val, ev)
        if div_reason:
            m_good = re.fullmatch(r"goods\[(\d+)\]\.total_price", fpath)
            if m_good:
                math_ok = _line_math_note(extraction.goods[int(m_good.group(1))])
                if math_ok:
                    div_reason = f"{div_reason}; {math_ok}"
            reasons[fpath] = div_reason

    # Channel 2 & 3: VLM self-reported uncertainty + One-way algebraic blast-radius clearance
    vlm_conf = extraction.field_confidence or {}
    for k, score in vlm_conf.items():
        if score >= 0.85:
            continue
        if k in ev_map and k not in reasons:
            val = _get_field_val(extraction, k)
            if not (ocr_independent and _check_vlm_ocr_divergence(k, val, ev_map[k]) is None):
                reasons[k] = f"Low model confidence ({score:.0%}), verify against source"
        elif k == "goods":
            for idx, g in enumerate(extraction.goods):
                row_math_ok = _line_math_note(g) is not None
                for attr in ("total_price", "net_weight", "package_count"):
                    cand = f"goods[{idx}].{attr}"
                    if getattr(g, attr, None) is None or cand not in ev_map or cand in reasons:
                        continue
                    c_val = getattr(g, attr)
                    ocr_clean = _check_vlm_ocr_divergence(cand, c_val, ev_map[cand]) is None
                    # Clear row cells when independent OCR agrees cleanly (and math holds if priced)
                    if ocr_independent and ocr_clean and (row_math_ok or g.unit_price is None):
                        continue
                    reasons[cand] = f"Table region flagged uncertain ({score:.0%}), verify cell"

    # Cross-document CRITICAL / WARNING conflicts referencing this file
    has_critical_conflict = False
    for m in cross_check_metrics or []:
        sev = m.get("severity")
        if sev not in {"CRITICAL", "WARNING"}:
            continue
        desc = str(m.get("description") or "")
        docs_involved = str(m.get("documents_involved") or "")
        if extraction.file not in desc and extraction.file not in docs_involved:
            continue
        fname = str(m.get("field_name") or "")
        if sev == "CRITICAL":
            has_critical_conflict = True
        targets: list[str] = []
        if fname in ev_map:
            targets.append(fname)
        if "net_weight" in fname:
            if "net_weight" in ev_map:
                targets.append("net_weight")
            for idx, g in enumerate(extraction.goods):
                if g.reference and g.reference in fname and f"goods[{idx}].net_weight" in ev_map:
                    targets.append(f"goods[{idx}].net_weight")
        if "gross_weight" in fname and "gross_weight" in ev_map:
            targets.append("gross_weight")
        if "total_packages" in fname and "total_packages" in ev_map:
            targets.append("total_packages")
        for t in targets:
            reasons[t] = f"[{sev}] {desc}"

    flagged_list = sorted(reasons.keys())
    if has_critical_conflict:
        lane = "conflict_hold"
    elif flagged_list:
        lane = "targeted_review"
    else:
        lane = "auto_cleared"
    return flagged_list, reasons, lane


def compute_flagged_fields(
    extraction: DocumentExtraction,
    grounding: DocumentGrounding,
    *,
    cross_check_metrics: list[dict[str, Any]] | None = None,
    diff_fields: set[str] | None = None,
    ocr_independent: bool = True,
) -> list[str]:
    """Return sorted list of flagged field paths warranting human verification."""
    flagged, _, _ = evaluate_document_verification(
        extraction,
        grounding,
        cross_check_metrics=cross_check_metrics,
        diff_fields=diff_fields,
        ocr_independent=ocr_independent,
    )
    return flagged


def _ground_visual(
    ext: DocumentExtraction,
    prepared: PreparedFile,
) -> dict[str, FieldEvidence]:
    target_pages = set(ext.pages or [1])
    spans: list[OCRSpan] = []
    for p in prepared.pages:
        if p.index not in target_pages:
            continue
        if p.text:
            # Born-digital text layer: ground to the line that carries the
            # value. Coordinates are line estimates, not OCR boxes.
            lines = [ln for ln in p.text.splitlines() if ln.strip()]
            for i, line in enumerate(lines):
                spans.append(
                    OCRSpan(
                        page=p.index,
                        text=line.strip(),
                        confidence=0.99,
                        bbox=BoundingBox(x=0.09, y=0.06 + i * 0.028, w=0.82, h=0.024),
                    )
                )
            continue
        if p.image_bytes is None:
            continue
        try:
            spans.extend(
                extract_ocr_spans(p.image_bytes, page=p.index, file_sha256=prepared.sha256)
            )
        except OSError:
            # macOS Vision unavailable (Linux/CI): no OCR spans for scans.
            continue

    if not spans:
        return {}

    evidence: dict[str, FieldEvidence] = {}

    for code_field in (
        "document_number",
        "mbl_number",
        "voyage_number",
        "incoterms",
        "currency",
        "port_of_loading_code",
        "port_of_discharge_code",
    ):
        val = getattr(ext, code_field, None)
        if val:
            sp = _match_code_span(str(val), spans)
            if sp:
                evidence[code_field] = _make_span_evidence(code_field, [sp])

    if ext.document_date:
        sp = _match_date_span(ext.document_date, spans)
        if sp:
            evidence["document_date"] = _make_span_evidence("document_date", [sp])

    for list_field in ("invoice_numbers", "purchase_order_numbers", "container_numbers"):
        items = getattr(ext, list_field, None) or []
        matched_spans = [sp for item in items if (sp := _match_code_span(str(item), spans))]
        if matched_spans:
            same_page = [s for s in matched_spans if s.page == matched_spans[0].page]
            evidence[list_field] = _make_span_evidence(list_field, same_page)

    for party_key in ("exporter", "consignee"):
        party = getattr(ext, party_key, None)
        if party and party.name:
            n_spans = _match_text_spans(party.name, spans)
            anchor_y = n_spans[0].bbox.center_y if n_spans else None
            if n_spans:
                evidence[f"{party_key}.name"] = _make_span_evidence(f"{party_key}.name", n_spans)
            if party.address:
                a_spans = _match_text_spans(
                    party.address, spans, anchor_y=anchor_y, multi_line=True
                )
                if a_spans:
                    evidence[f"{party_key}.address"] = _make_span_evidence(
                        f"{party_key}.address", a_spans
                    )
            if party.country:
                c_is_iso = len(party.country) == 2
                c_query = _COUNTRY_SYNONYMS.get(party.country.upper(), party.country)
                c_spans = _match_text_spans(c_query, spans, anchor_y=anchor_y)
                if c_spans:
                    evidence[f"{party_key}.country"] = _make_span_evidence(
                        f"{party_key}.country", c_spans, is_inferred=c_is_iso
                    )

    for txt_field in ("carrier_name", "vessel_name", "port_of_loading", "port_of_discharge"):
        tval = getattr(ext, txt_field, None)
        if tval:
            tspans = _match_text_spans(str(tval), spans)
            if tspans:
                evidence[txt_field] = _make_span_evidence(txt_field, tspans)

    for port_field, code_field in (
        ("port_of_loading", "port_of_loading_code"),
        ("port_of_discharge", "port_of_discharge_code"),
    ):
        if getattr(ext, code_field, None) and code_field not in evidence and port_field in evidence:
            src_ev = evidence[port_field]
            evidence[code_field] = FieldEvidence(
                field_path=code_field,
                page=src_ev.page,
                bbox=src_ev.bbox,
                matched_text=src_ev.matched_text,
                confidence=src_ev.confidence,
                is_inferred=True,
            )

    if ext.country_of_origin:
        c_orig = _COUNTRY_SYNONYMS.get(ext.country_of_origin.upper(), ext.country_of_origin)
        orig_spans = _match_text_spans(c_orig, spans)
        if orig_spans:
            evidence["country_of_origin"] = _make_span_evidence(
                "country_of_origin", orig_spans, is_inferred=(len(ext.country_of_origin) == 2)
            )

    for tot_field in ("total_amount", "total_packages", "net_weight", "gross_weight"):
        num_val = getattr(ext, tot_field, None)
        if num_val is not None:
            sp = _match_number_span(float(num_val), spans, prefer_bottom=True)
            if sp:
                evidence[tot_field] = _make_span_evidence(tot_field, [sp])

    for u_field, anchor_field in (
        ("package_type", "total_packages"),
        ("weight_unit", "net_weight"),
    ):
        uval = getattr(ext, u_field, None)
        if uval:
            anc = (
                evidence[anchor_field].bbox.center_y
                if anchor_field in evidence and evidence[anchor_field].bbox
                else None
            )
            usp = _match_unit_or_pkg_span(str(uval), spans, anchor_y=anc)
            if usp:
                evidence[u_field] = _make_span_evidence(u_field, [usp])

    claimed_row_anchors: set[int] = set()
    col_x_by_attr: dict[str, tuple[float, float]] = {}
    for idx, g in enumerate(ext.goods):
        row_anchor: OCRSpan | None = None
        if g.lot_number:
            row_anchor = _match_code_span(g.lot_number, spans, exclude_ids=claimed_row_anchors)
        if row_anchor is None and g.reference:
            row_anchor = _match_code_span(g.reference, spans, exclude_ids=claimed_row_anchors)
        if row_anchor is None and g.description:
            d_hits = _match_text_spans(g.description, spans)
            row_anchor = d_hits[0] if d_hits else None

        row_y: float | None = None
        page_spans = spans
        if row_anchor is not None:
            claimed_row_anchors.add(id(row_anchor))
            row_y = row_anchor.bbox.center_y
            page_spans = [s for s in spans if s.page == row_anchor.page]

        for code_attr in ("reference", "lot_number", "hs_code", "container_number"):
            cval = getattr(g, code_attr, None)
            if cval:
                sp = _match_code_span(str(cval), page_spans, anchor_y=row_y)
                if sp:
                    evidence[f"goods[{idx}].{code_attr}"] = _make_span_evidence(
                        f"goods[{idx}].{code_attr}", [sp]
                    )

        for sym_attr in ("package_type", "weight_unit"):
            sval = getattr(g, sym_attr, None)
            if sval:
                usp = _match_unit_or_pkg_span(str(sval), page_spans, anchor_y=row_y)
                if usp:
                    evidence[f"goods[{idx}].{sym_attr}"] = _make_span_evidence(
                        f"goods[{idx}].{sym_attr}", [usp]
                    )

        if g.description:
            dspans = _match_text_spans(g.description, page_spans, anchor_y=row_y)
            if dspans:
                evidence[f"goods[{idx}].description"] = _make_span_evidence(
                    f"goods[{idx}].description", dspans
                )

        for num_attr in (
            "package_count",
            "quantity_pieces",
            "unit_price",
            "total_price",
            "net_weight",
            "gross_weight",
        ):
            nval = getattr(g, num_attr, None)
            if nval is not None:
                col_geom = col_x_by_attr.get(num_attr)
                sp = _match_number_span(
                    float(nval),
                    page_spans,
                    anchor_y=row_y,
                    anchor_x=col_geom[0] if col_geom else None,
                )
                if sp:
                    col_x_by_attr.setdefault(num_attr, (sp.bbox.x, sp.bbox.w))
                    evidence[f"goods[{idx}].{num_attr}"] = _make_span_evidence(
                        f"goods[{idx}].{num_attr}", [sp]
                    )
                elif (
                    row_anchor is not None
                    and row_y is not None
                    and col_geom is not None
                    and num_attr != "quantity_pieces"
                ):
                    # Row-y × Column-x grid intersection for stamped/handwritten cells missed by OCR
                    cx, cw = col_geom
                    rh = max(0.012, row_anchor.bbox.h)
                    evidence[f"goods[{idx}].{num_attr}"] = FieldEvidence(
                        field_path=f"goods[{idx}].{num_attr}",
                        page=row_anchor.page,
                        bbox=BoundingBox(
                            x=round(cx, 4),
                            y=round(_clamp01(row_y - rh * 0.5), 4),
                            w=round(cw, 4),
                            h=round(rh, 4),
                        ),
                        matched_text="[occluded / visual-only]",
                        confidence=0.0,
                        is_inferred=False,
                    )

    return evidence


@dataclass
class _XlsxCell:
    page: int
    sheet: str
    row_num: int
    coord: str
    value_str: str


def _ground_xlsx(ext: DocumentExtraction, prepared: PreparedFile) -> dict[str, FieldEvidence]:
    cells: list[_XlsxCell] = []
    for p in prepared.pages:
        sheet = p.sheet_name or f"Sheet{p.index}"
        for line in p.text.splitlines():
            if line.startswith("==="):
                continue
            for part in line.split(" | "):
                if "=" not in part:
                    continue
                coord, rest = part.split("=", 1)
                coord = coord.strip()
                val_clean = re.sub(r"\s*\[formula:.*\]$", "", rest).strip()
                m_row = re.search(r"(\d+)$", coord)
                row_num = int(m_row.group(1)) if m_row else 0
                cells.append(
                    _XlsxCell(
                        page=p.index,
                        sheet=sheet,
                        row_num=row_num,
                        coord=coord,
                        value_str=val_clean,
                    )
                )

    if not cells:
        return {}

    primary_cells = [c for c in cells if c.page == cells[0].page]
    evidence: dict[str, FieldEvidence] = {}

    def _cell_ev(fpath: str, cell: _XlsxCell, *, is_inferred: bool = False) -> FieldEvidence:
        return FieldEvidence(
            field_path=fpath,
            page=cell.page,
            cell=f"{cell.sheet}!{cell.coord}",
            matched_text=cell.value_str[:120],
            confidence=1.0,
            is_inferred=is_inferred,
        )

    for attr in (
        "document_number",
        "vessel_name",
        "voyage_number",
        "port_of_loading",
        "port_of_discharge",
    ):
        val = getattr(ext, attr, None)
        if val:
            target = _compact_code(str(val))
            for c in primary_cells:
                if target and target in _compact_code(c.value_str):
                    evidence[attr] = _cell_ev(attr, c)
                    break

    if ext.document_date:
        for c in primary_cells:
            for m in re.finditer(r"\d{1,2}/\d{1,2}/\d{4}", c.value_str):
                if parse_date_iso(m.group(0)) == ext.document_date:
                    evidence["document_date"] = _cell_ev("document_date", c)
                    break

    for party_key in ("exporter", "consignee"):
        party = getattr(ext, party_key, None)
        if party and party.name:
            toks = [t for t in strip_accents(party.name.lower()).split() if len(t) >= 4]
            for c in primary_cells:
                if toks and any(t in strip_accents(c.value_str.lower()) for t in toks[:2]):
                    evidence[f"{party_key}.name"] = _cell_ev(f"{party_key}.name", c)
                    break
        if party and party.address:
            atoks = [
                t
                for t in re.split(r"[^a-z0-9]+", strip_accents(party.address.lower()))
                if len(t) >= 4
            ]
            for c in primary_cells:
                if atoks and any(t in strip_accents(c.value_str.lower()) for t in atoks[:3]):
                    evidence[f"{party_key}.address"] = _cell_ev(f"{party_key}.address", c)
                    break
        if party and party.country:
            ctoks = _COUNTRY_SYNONYMS.get(party.country.upper(), party.country).lower().split()
            for c in primary_cells:
                if any(t in strip_accents(c.value_str.lower()) for t in ctoks):
                    evidence[f"{party_key}.country"] = _cell_ev(
                        f"{party_key}.country", c, is_inferred=(len(party.country) == 2)
                    )
                    break

    for list_attr in ("invoice_numbers", "purchase_order_numbers", "container_numbers"):
        items = getattr(ext, list_attr, None) or []
        for item in items:
            t_code = _compact_code(str(item))
            found = next(
                (c for c in primary_cells if t_code and t_code in _compact_code(c.value_str)), None
            )
            if found:
                evidence[list_attr] = _cell_ev(list_attr, found)
                break

    for port_field, code_field in (
        ("port_of_loading", "port_of_loading_code"),
        ("port_of_discharge", "port_of_discharge_code"),
    ):
        if getattr(ext, code_field, None) and port_field in evidence:
            src_ev = evidence[port_field]
            evidence[code_field] = FieldEvidence(
                field_path=code_field,
                page=src_ev.page,
                cell=src_ev.cell,
                matched_text=src_ev.matched_text,
                confidence=src_ev.confidence,
                is_inferred=True,
            )

    if ext.country_of_origin:
        ctoks = (
            _COUNTRY_SYNONYMS.get(ext.country_of_origin.upper(), ext.country_of_origin)
            .lower()
            .split()
        )
        for c in primary_cells:
            if any(t in strip_accents(c.value_str.lower()) for t in ctoks):
                evidence["country_of_origin"] = _cell_ev(
                    "country_of_origin", c, is_inferred=(len(ext.country_of_origin) == 2)
                )
                break

    for u_attr in ("package_type", "weight_unit"):
        uval = getattr(ext, u_attr, None)
        if uval:
            terms = _UNIT_SYNONYMS.get(str(uval).upper(), (str(uval).upper(),))
            for c in primary_cells:
                up = strip_accents(c.value_str.upper())
                if any(re.search(rf"(?<![A-Z]){re.escape(t)}(?![A-Z])", up) for t in terms):
                    evidence[u_attr] = _cell_ev(u_attr, c)
                    break

    for tot_attr in ("total_packages", "net_weight", "gross_weight"):
        nval = getattr(ext, tot_attr, None)
        if nval is not None:
            for c in reversed(primary_cells):
                nums = _numbers_in_text(c.value_str)
                if any(abs(v - float(nval)) <= 1e-3 for v in nums):
                    evidence[tot_attr] = _cell_ev(tot_attr, c)
                    break

    claimed_rows: set[int] = set()
    for idx, g in enumerate(ext.goods):
        target_row: int | None = None
        for c in primary_cells:
            if c.row_num in claimed_rows:
                continue
            if g.reference and _compact_code(g.reference) == _compact_code(c.value_str):
                row_cells = [rc for rc in primary_cells if rc.row_num == c.row_num]
                if not g.lot_number or any(
                    _compact_code(g.lot_number) == _compact_code(rc.value_str) for rc in row_cells
                ):
                    target_row = c.row_num
                    claimed_rows.add(c.row_num)
                    break

        row_scope = (
            [c for c in primary_cells if c.row_num == target_row] if target_row else primary_cells
        )
        for s_attr in ("reference", "lot_number", "description", "container_number"):
            sval = getattr(g, s_attr, None)
            if sval:
                t_code = _compact_code(str(sval))
                scope = primary_cells if s_attr == "container_number" else row_scope
                best = [
                    c
                    for c in scope
                    if t_code
                    and t_code in _compact_code(c.value_str)
                    and (target_row is None or c.row_num <= target_row)
                ]
                if best:
                    evidence[f"goods[{idx}].{s_attr}"] = _cell_ev(
                        f"goods[{idx}].{s_attr}", best[-1]
                    )

        for n_attr in ("package_count", "quantity_pieces", "net_weight", "gross_weight"):
            nv = getattr(g, n_attr, None)
            if nv is not None:
                for c in row_scope:
                    if any(abs(v - float(nv)) <= 1e-3 for v in _numbers_in_text(c.value_str)):
                        evidence[f"goods[{idx}].{n_attr}"] = _cell_ev(f"goods[{idx}].{n_attr}", c)
                        break

        for sym_attr in ("package_type", "weight_unit"):
            sv = getattr(g, sym_attr, None)
            if sv:
                terms = _UNIT_SYNONYMS.get(str(sv).upper(), (str(sv).upper(),))
                found_c = next(
                    (
                        c
                        for c in (row_scope + primary_cells)
                        if any(
                            re.search(
                                rf"(?<![A-Z]){re.escape(t)}(?![A-Z])",
                                strip_accents(c.value_str.upper()),
                            )
                            for t in terms
                        )
                    ),
                    None,
                )
                if found_c:
                    evidence[f"goods[{idx}].{sym_attr}"] = _cell_ev(
                        f"goods[{idx}].{sym_attr}", found_c
                    )

    return evidence
