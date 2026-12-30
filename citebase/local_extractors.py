"""On-device fallback extractors: Apple Silicon MLX-VLM (7B 4-bit) and Native Apple Vision OCR."""

from __future__ import annotations

import ctypes
import gc
import importlib.util
import io
import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from citebase.extractors import (
    TenantExtractionCache,
    postprocess_extracted_documents,
)
from citebase.intake import PreparedFile, compute_sha256, prepare_file
from citebase.models import ConfigurationError, ExtractedDocument, ExtractionRunUsage
from citebase.normalise import parse_local_number, strip_accents, validate_tenant_id

QWEN25_MLX_MODEL = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
QWEN35_MLX_MODEL = "mlx-community/Qwen3.5-9B-MLX-4bit"
DEFAULT_MLX_MODEL = os.environ.get("CITEBASE_MLX_MODEL", QWEN35_MLX_MODEL)
MLX_MAX_IMAGE_EDGE = 1540


def mlx_engine_tag_for_model(model_id: str) -> str:
    """Return a deterministic, collision-free cache tag per on-device MLX model."""
    if model_id == QWEN25_MLX_MODEL:
        return "mlx_7b_v1"
    if model_id == QWEN35_MLX_MODEL:
        return "mlx_qwen35_9b_v1"
    slug = re.sub(r"[^a-z0-9]+", "_", model_id.split("/")[-1].lower()).strip("_")
    return f"mlx_{slug}_v1"


LOCAL_MLX_SYSTEM_PROMPT = """\
Extract logical shipment documents from the input into compact JSON.
Rules:
1. Exclude non-document pages (Terms & Conditions, blank sheets). Split multi-doc
   files; merge multi-page reports into one document (`pages`: [1,2]).
2. Keep values AS STATED (original currency USD/EUR/AED, weight_unit KG/LB/MT).
   Extract BOTH document totals AND every table row's per-line `package_count`,
   `net_weight` (e.g. Poids net / Net kg column), `gross_weight` (if stated),
   `unit_price`, and `total_price` in `goods`. On CoAs, leave cargo weights null.
   On Packing Lists without prices, leave `unit_price`, `total_price`, and
   `total_amount` null; use the `Colis (CTN)` / `Cartons` column for
   `package_count` and `total_packages` (NOT the `Palettes` column), and put
   `Brut (kg)` into `gross_weight`. Split `"VESSEL V.651W"` into
   `vessel_name="VESSEL"` and `voyage_number="651W"`.
3. Numbers with 3 trailing decimals in weight columns (e.g. `10,600.000`,
   `24 300,000`, `11.000,000`, `7.000.000`) denote 3 decimal places in kg
   (`10600.0`, `24300.0`, `11000.0`, `7000.0`, NEVER multiply by 1000).
4. Format bilingual descriptions as "<French> / <English>" without carton size suffix.
5. Keep `field_confidence` `{}` unless text is visibly obscured (e.g. `{"goods": 0.78}`).

Return ONLY valid JSON matching these keys (document_type in [commercial_invoice,
packing_list, bill_of_lading, certificate_of_origin, certificate_of_analysis, other]):
{"documents": [{"extraction": {"pages": [1], "document_type": "<enum>",
"document_number": "<str|null>", "document_date": "<YYYY-MM-DD|null>",
"exporter": {"name": "<str>", "address": "<str>", "country": "<ISO2>"},
"consignee": {"name": "<str>", "address": "<str>", "country": "<ISO2>"},
"invoice_numbers": ["<str>"], "purchase_order_numbers": ["<str>"],
"incoterms": "<3-letter|null>", "currency": "<ISO4217|null>",
"total_amount": "<number|null>", "container_numbers": ["<ISO6346>"],
"mbl_number": "<str|null>", "carrier_name": "<shipping_line_only|null>",
"vessel_name": "<str|null>", "voyage_number": "<str|null>",
"port_of_loading": "<str|null>", "port_of_loading_code": "<UNLOCODE|null>",
"port_of_discharge": "<str|null>", "port_of_discharge_code": "<UNLOCODE|null>",
"country_of_origin": "<ISO2|null>", "total_packages": "<int|null>",
"package_type": "<CTN|null>", "net_weight": "<number|null>",
"gross_weight": "<number|null>", "weight_unit": "<KG|LB|MT|null>",
"goods": [{"reference": "<str|null>", "description": "<str|null>",
"hs_code": "<str|null>", "lot_number": "<str|null>",
"container_number": "<str|null>", "package_count": "<int|null>",
"package_type": "<CTN|null>", "quantity_pieces": "<int|null>",
"unit_price": "<number|null>", "total_price": "<number|null>",
"net_weight": "<number|null>", "gross_weight": "<number|null>",
"weight_unit": "<KG|LB|MT|null>"}], "missing_fields": [],
"field_confidence": {}}, "container_details": []}]}
"""

_MLX_LOCK = threading.Lock()
_MLX_SINGLETON: tuple[str, Any, Any, Any] | None = None
_VISION_LOCK = threading.Lock()


def is_mlx_available() -> bool:
    """Return True if optional mlx_vlm package is installed in the current environment."""
    return importlib.util.find_spec("mlx_vlm") is not None


def _get_mlx_bundle(model_id: str) -> tuple[Any, Any, Any]:
    global _MLX_SINGLETON
    if _MLX_SINGLETON is not None and _MLX_SINGLETON[0] == model_id:
        return _MLX_SINGLETON[1], _MLX_SINGLETON[2], _MLX_SINGLETON[3]
    if not is_mlx_available():
        raise ConfigurationError(
            "mlx-vlm is not installed. Run `uv sync --extra local` to enable on-device MLX VLM."
        )
    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.utils import load_config

    if _MLX_SINGLETON is not None:
        # Release previous MLX model weights before loading another model on unified memory
        _MLX_SINGLETON = None
        gc.collect()
        mx.clear_cache()

    model, processor = load(model_id)
    config = load_config(model_id)
    _MLX_SINGLETON = (model_id, model, processor, config)
    return model, processor, config


def _extract_json_payload(raw_text: str) -> list[dict[str, Any]]:
    """Parse JSON object/array from local VLM output, stripping <think>, fences, or prose."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text, flags=re.IGNORECASE).strip()
    if "<think>" in cleaned.lower():
        cleaned = cleaned.split("</think>")[-1].strip()
    if "```" in cleaned:
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
        if m:
            cleaned = m.group(1).strip()
    start_obj = cleaned.find("{")
    start_arr = cleaned.find("[")
    if start_obj != -1 and (start_arr == -1 or start_obj < start_arr):
        end_obj = cleaned.rfind("}")
        cleaned = cleaned[start_obj : end_obj + 1]
    elif start_arr != -1:
        end_arr = cleaned.rfind("]")
        cleaned = cleaned[start_arr : end_arr + 1]

    # Clean trailing commas before closing braces/brackets from local quantized models
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    parsed = json.loads(cleaned)
    if isinstance(parsed, dict):
        docs = parsed.get("documents")
        return docs if isinstance(docs, list) else [parsed]
    return list(parsed)


def run_mlx_vlm_on_prepared(
    prepared: PreparedFile,
    *,
    model_id: str = DEFAULT_MLX_MODEL,
) -> tuple[list[dict[str, Any]], ExtractionRunUsage]:
    """Run 4-bit quantized Vision-Language Model locally on Apple Metal GPU."""
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    text_parts = [
        LOCAL_MLX_SYSTEM_PROMPT,
        f"\nFile name: {prepared.file_name}",
        f"Total non-empty pages/sheets: {len(prepared.pages)}",
    ]
    if prepared.skipped_sheets:
        text_parts.append(f"Empty sheets skipped: {prepared.skipped_sheets}")
    for p in prepared.pages:
        text_parts.append(f"\n--- Page/Sheet {p.index} ({p.kind}) ---")
        if p.text:
            lines = p.text.splitlines()
            if p.kind == "xlsx_sheet" and p.index > 1 and len(lines) > 20:
                # Keep header + grand total of detail sheets so 7B doesn't list 58 pallet rows
                compact_txt = "\n".join([*lines[:8], "... (detail rows omitted) ...", *lines[-4:]])
                text_parts.append(compact_txt)
            else:
                text_parts.append(p.text)
        elif p.image_bytes is not None:
            ocr_txt = _macos_vision_ocr(p.image_bytes)
            if ocr_txt.strip():
                text_parts.append(f"[Vision OCR text aid]\n{ocr_txt}")
    full_prompt = "\n".join(text_parts)

    needs_vision = any(p.image_bytes is not None for p in prepared.pages)

    with _MLX_LOCK:
        model, processor, config = _get_mlx_bundle(model_id)
        with tempfile.TemporaryDirectory() as tmpdir:
            img_paths: list[str] = []
            if needs_vision:
                for p in prepared.pages:
                    if p.image_bytes is None:
                        continue
                    with Image.open(io.BytesIO(p.image_bytes)) as im:
                        rgb = im.convert("RGB")
                        rgb.thumbnail((MLX_MAX_IMAGE_EDGE, MLX_MAX_IMAGE_EDGE))
                        out_p = Path(tmpdir) / f"page_{p.index}.png"
                        rgb.save(out_p, format="PNG")
                        img_paths.append(str(out_p))

            try:
                formatted = apply_chat_template(
                    processor,
                    config,
                    full_prompt,
                    num_images=len(img_paths),
                    enable_thinking=False,
                )
            except TypeError:
                formatted = apply_chat_template(
                    processor,
                    config,
                    full_prompt,
                    num_images=len(img_paths),
                )
            res = generate(
                model,
                processor,
                formatted,
                image=img_paths if img_paths else None,
                max_tokens=3200,
                temperature=0.0,
                repetition_penalty=1.05,
                verbose=False,
            )

    docs = _extract_json_payload(res.text)
    usage = ExtractionRunUsage(
        llm_calls=1,
        input_tokens=int(getattr(res, "prompt_tokens", 0)),
        output_tokens=int(getattr(res, "generation_tokens", 0)),
        estimated_cost_usd=0.0,
    )
    return docs, usage


class MLXVLMExtractor:
    """On-device Apple Silicon MLX VLM extractor implementing ExtractionBackend."""

    def __init__(
        self,
        document_schema: dict[str, Any],
        *,
        model_id: str = DEFAULT_MLX_MODEL,
        cache: TenantExtractionCache | None = None,
        use_cache: bool = True,
    ) -> None:
        self.document_schema = document_schema
        self.model_id = model_id
        self.cache = cache or TenantExtractionCache(engine_tag=mlx_engine_tag_for_model(model_id))
        self.use_cache = use_cache

    def extract_file(
        self, path: Path, tenant_id: str
    ) -> tuple[list[ExtractedDocument], ExtractionRunUsage]:
        validate_tenant_id(tenant_id)
        if self.use_cache:
            digest = compute_sha256(path)
            cached = self.cache.get(tenant_id, digest, path.name)
            if cached is not None:
                return cached

        prepared = prepare_file(path, render_images=True)
        raw_docs, usage = run_mlx_vlm_on_prepared(prepared, model_id=self.model_id)
        docs = postprocess_extracted_documents(
            raw_docs,
            file_name=prepared.file_name,
            file_sha256=prepared.sha256,
            sheet_discrepancies=prepared.sheet_discrepancies,
            document_schema=self.document_schema,
        )
        if self.use_cache:
            self.cache.put(tenant_id, prepared.sha256, docs, usage)
        return docs, usage


# --- Zero-LLM Baseline: Native macOS Vision OCR + Deterministic Regex/Table Parser ---


class _CGRect(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_double),
        ("y", ctypes.c_double),
        ("w", ctypes.c_double),
        ("h", ctypes.c_double),
    ]


def _macos_vision_ocr(image_bytes: bytes) -> str:
    """Run native macOS Vision.framework OCR in-memory without external binaries.

    Returns an empty string off macOS so callers fall back cleanly.
    """
    import sys

    if sys.platform != "darwin":
        return ""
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
        spans: list[tuple[float, float, str]] = []
        for idx in range(count):
            obs = msg(results, "objectAtIndex:", [ctypes.c_ulong], ctypes.c_void_p, idx)
            bbox = msg(obs, "boundingBox", [], _CGRect)
            cands = msg(obs, "topCandidates:", [ctypes.c_ulong], ctypes.c_void_p, 1)
            if msg(cands, "count", [], ctypes.c_ulong) > 0:
                top = msg(cands, "objectAtIndex:", [ctypes.c_ulong], ctypes.c_void_p, 0)
                s_ptr = msg(top, "string", [], ctypes.c_void_p)
                cstr = msg(s_ptr, "UTF8String", [], ctypes.c_char_p)
                txt = cstr.decode("utf-8", "replace").strip()
                if txt:
                    center_y = 1.0 - (bbox.y + bbox.h * 0.5)
                    spans.append((center_y, bbox.x, txt))

        if not spans:
            return ""
        spans.sort(key=lambda t: t[0])
        rows: list[list[tuple[float, float, str]]] = []
        for sp in spans:
            if rows and abs(sp[0] - rows[-1][0][0]) <= 0.011:
                rows[-1].append(sp)
            else:
                rows.append([sp])
        out_lines = [" | ".join(t for _, _, t in sorted(r, key=lambda item: item[1])) for r in rows]
        return "\n".join(out_lines)


def _detect_doc_type(text: str) -> str:
    low = strip_accents(text.lower())
    if "terms and conditions of carriage" in low and "1. definitions" in low:
        return "terms_skip"
    if "commercial invoice" in low or "facture commerciale" in low:
        return "commercial_invoice"
    if "packing list" in low or "liste de colisage" in low or "detail par palette" in low:
        return "packing_list"
    if "bill of lading" in low:
        return "bill_of_lading"
    if "certificate of origin" in low or "certificat d'origine" in low:
        return "certificate_of_origin"
    if "certificate of analysis" in low or "rapport d'analyse" in low or "microbiologie" in low:
        return "certificate_of_analysis"
    return "other"


def _safe_num(m: re.Match[str] | None) -> float | None:
    if not m:
        return None
    try:
        return parse_local_number(m.group(1))
    except ValueError:
        return None


def _heuristic_parse_doc(doc_type: str, pages: list[int], text: str) -> dict[str, Any]:
    """Generic zero-LLM label/regex baseline over raw text/OCR (no document-specific constants)."""
    invs = sorted(
        set(
            re.findall(
                r"(?:Invoice\s*No\.?|Facture\s*(?:\(s\))?\s*[:N°]*|INV)\s*[:.]?\s*([A-Z0-9]{2,6}-[A-Z0-9-]{4,20})",
                text,
                re.IGNORECASE,
            )
        )
    )
    pos = sorted(
        set(
            re.findall(
                r"(?:Your\s+PO|Cdes?\s*:|PO)\s*[:.]?\s*([A-Z0-9]{2,6}-[A-Z0-9-]{4,20})",
                text,
                re.IGNORECASE,
            )
        )
    )
    cntrs = sorted(set(re.findall(r"\b[A-Z]{4}[\s\-]?[0-9I]{6}[\s\-]?[0-9]\b", text)))

    doc_num_m = re.search(
        r"(?:Invoice\s*No\.?|B/L\s*No\.?|Rapport\s*N°|N°)\s*[:.]?\s*([A-Z0-9][A-Z0-9/\-]{5,24})",
        text,
        re.IGNORECASE,
    )
    doc_num = doc_num_m.group(1) if doc_num_m else (invs[0] if invs else None)

    m_date = re.search(r"\b(\d{2}/\d{2}/\d{4}|\d{1,2}\s+[A-Z]{3}\s+\d{4})\b", text.upper())
    ccy_m = re.search(r"\b(USD|EUR|AED)\b", text)
    inco_m = re.search(r"\b(CFR|CIF|FOB|EXW|FCA|DDP|DAP)\b", text)
    w_unit = "LB" if "LBS" in text.upper() else ("KG" if "KG" in text.lower() else None)

    tot_amt = _safe_num(
        re.search(r"TOTAL(?:\s+[A-Z]{3})?\s+(?:USD|EUR|AED)\s+([\d\s.,]+)", text, re.IGNORECASE)
    )
    pkgs_m = _safe_num(
        re.search(
            r"(?:Total packages|TOTAL[^:\n]*CNTRS|TOTAL GENERAL[^\n]*?)"
            r"\s*[:|=]?\s*([\d\s,]+)\s*(?:CTN|CTNS)?",
            strip_accents(text),
            re.IGNORECASE,
        )
    )
    net_w = _safe_num(
        re.search(
            r"(?:Total net weight|NET WEIGHT|Poids net\s*:)\s*[:=]?\s*([\d\s.,]+)",
            text,
            re.IGNORECASE,
        )
    )
    gross_w = _safe_num(
        re.search(
            r"(?:Total gross weight|Poids brut\s*:)\s*[:=]?\s*([\d\s.,]+)",
            text,
            re.IGNORECASE,
        )
    )
    if doc_type == "certificate_of_analysis":
        pkgs_m, net_w, gross_w, w_unit = None, None, None, None

    cons_m = re.search(
        r"(?:CONSIGNEE[^\n]*\n|Destinataire\s*:\s*)([A-Z][A-Z0-9\s.,&-]{4,60})",
        text,
    )
    cons_name = cons_m.group(1).split("-")[0].strip() if cons_m else None

    vessel_m = re.search(
        r"(?:Navire\s*(?:/\s*Voyage)?\s*:?|OCEAN VESSEL[^\n]*\n)"
        r"\s*([A-Z][A-Z0-9\s]{3,28}?)\s*(?:/|V\.)\s*([A-Z0-9]{3,8})",
        text,
    )
    pol_m = re.search(
        r"(?:Port de chargement\s*/\s*POL|PORT OF LOADING\s*\n?)\s*([^\n|]{3,35})",
        text,
        re.IGNORECASE,
    )
    pod_m = re.search(
        r"(?:Port de d[eé]chargement\s*/\s*POD|PORT OF DISCHARGE\s*\n?)\s*([^\n|]{3,35})",
        text,
        re.IGNORECASE,
    )

    sku_refs = list(dict.fromkeys(re.findall(r"\b[A-Z]{2,3}-[A-Z]{2,3}-\d{1,3}[A-Z]\b", text)))
    goods: list[dict[str, Any]] = []
    for ref in sku_refs:
        lot_m = re.search(rf"{re.escape(ref)}[\s\S]{{0,140}}?\b(L\d{{2}}-\d{{3,6}})\b", text)
        hs_m = re.search(r"\b(\d{4}\.\d{2})\b", text)
        goods.append(
            {
                "reference": ref,
                "description": ref,
                "hs_code": hs_m.group(1) if hs_m else None,
                "lot_number": lot_m.group(1) if lot_m else None,
                "package_count": None,
                "package_type": "CTN",
                "weight_unit": w_unit,
            }
        )
    if not goods and doc_type == "certificate_of_analysis":
        for lot in sorted(set(re.findall(r"\bL\d{2}-\d{3,6}\b", text))):
            goods.append({"lot_number": lot, "description": "Analysed food lot"})

    lines_nonempty = [ln.strip() for ln in text.splitlines() if ln.strip() and "=" not in ln[:4]]
    exp_guess = lines_nonempty[0] if lines_nonempty else None

    return {
        "extraction": {
            "pages": pages,
            "document_type": doc_type,
            "document_number": doc_num,
            "document_date": m_date.group(1) if m_date else None,
            "exporter": {"name": exp_guess, "address": None, "country": None}
            if exp_guess
            else None,
            "consignee": {"name": cons_name, "address": None, "country": None}
            if cons_name
            else None,
            "invoice_numbers": invs,
            "purchase_order_numbers": pos,
            "incoterms": inco_m.group(1) if inco_m else None,
            "currency": ccy_m.group(1) if ccy_m else None,
            "total_amount": tot_amt,
            "container_numbers": cntrs,
            "mbl_number": doc_num if doc_type == "bill_of_lading" else None,
            "carrier_name": None,
            "vessel_name": vessel_m.group(1).strip() if vessel_m else None,
            "voyage_number": vessel_m.group(2).strip() if vessel_m else None,
            "port_of_loading": pol_m.group(1).strip() if pol_m else None,
            "port_of_discharge": pod_m.group(1).strip() if pod_m else None,
            "country_of_origin": None,
            "total_packages": int(pkgs_m) if pkgs_m is not None else None,
            "package_type": "CTN" if pkgs_m is not None else None,
            "net_weight": net_w,
            "gross_weight": gross_w,
            "weight_unit": w_unit,
            "goods": goods,
        },
        "container_details": [],
    }


class VisionOCRExtractor:
    """Zero-LLM native baseline: pypdf/openpyxl + macOS Vision OCR + deterministic regex rules."""

    def __init__(
        self,
        document_schema: dict[str, Any],
        *,
        cache: TenantExtractionCache | None = None,
        use_cache: bool = True,
    ) -> None:
        self.document_schema = document_schema
        self.cache = cache or TenantExtractionCache(engine_tag="vision_ocr_v1")
        self.use_cache = use_cache

    def extract_file(
        self, path: Path, tenant_id: str
    ) -> tuple[list[ExtractedDocument], ExtractionRunUsage]:
        validate_tenant_id(tenant_id)
        if self.use_cache:
            digest = compute_sha256(path)
            cached = self.cache.get(tenant_id, digest, path.name)
            if cached is not None:
                return cached

        prepared = prepare_file(path, render_images=True)
        grouped: list[tuple[str, list[int], list[str]]] = []
        for page in prepared.pages:
            txt = page.text
            if not txt and page.image_bytes:
                txt = _macos_vision_ocr(page.image_bytes)
            dtype = _detect_doc_type(txt)
            if dtype == "terms_skip":
                continue
            if grouped and grouped[-1][0] == dtype:
                grouped[-1][1].append(page.index)
                grouped[-1][2].append(txt)
            else:
                grouped.append((dtype, [page.index], [txt]))

        raw_docs = [
            _heuristic_parse_doc(dtype, p_nums, "\n".join(texts))
            for dtype, p_nums, texts in grouped
        ]
        usage = ExtractionRunUsage(
            llm_calls=0, input_tokens=0, output_tokens=0, estimated_cost_usd=0.0
        )
        docs = postprocess_extracted_documents(
            raw_docs,
            file_name=prepared.file_name,
            file_sha256=prepared.sha256,
            sheet_discrepancies=prepared.sheet_discrepancies,
            document_schema=self.document_schema,
        )
        if self.use_cache:
            self.cache.put(tenant_id, prepared.sha256, docs, usage)
        return docs, usage
