"""Swappable extraction backend, multi-provider VLM client, post-validation, and tenant cache."""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Protocol

import httpx
import jsonschema
from dotenv import load_dotenv

from citebase.config import (
    DEFAULT_CACHE_DIR,
    EXPECTED_FIELDS_BY_DOC_TYPE,
    EXTRACTOR_CACHE_VERSION,
    estimate_cost_usd,
)
from citebase.intake import PreparedFile, compute_sha256, prepare_file
from citebase.models import (
    ConfigurationError,
    DocumentExtraction,
    ExtractedContainerDetail,
    ExtractedDocument,
    ExtractedGoodLine,
    ExtractionRunUsage,
    NormalizationNote,
    Party,
    SchemaValidationError,
    SheetDiscrepancy,
    TenantIsolationError,
)
from citebase.normalise import (
    compute_pieces,
    entities_equal,
    infer_unlocode,
    is_customs_broker_entity,
    normalise_container_number,
    normalise_country_code,
    parse_date_iso,
    parse_local_number,
    validate_tenant_id,
)

EXTRACTION_SYSTEM_PROMPT = """\
You are a precise customs document extraction engine.
Given the pages or worksheets of an uploaded shipment file, segment the file
into logical documents and extract each document into JSON.

CRITICAL RULES:
1. Multi-document & non-document pages/sheets:
   - One file can contain MORE THAN ONE logical document (e.g., Page 1
     Certificate of Origin, Pages 2-3 Certificate of Analysis).
   - Multi-page documents (e.g., Page 1/2 and Page 2/2 of the same report, or
     multiple non-empty sheets of one Packing List workbook) MUST be merged
     into ONE logical document with `pages` listing all 1-based numbers.
   - Pages that are NOT standalone shipment documents (e.g., carrier Terms and
     Conditions of Carriage on the reverse of a Bill of Lading, blank sheets)
     MUST be completely excluded.
2. Values AS STATED:
   - Keep original currency (USD, EUR, AED) and original weight_unit ("KG",
     "LB", "MT"). Never convert units or currencies.
   - For multi-sheet Excel Packing Lists, extract the primary summary sheet's
     stated line and grand total numbers AS STATED (do not silently overwrite
     summary typos with detail sheets).
   - On Certificates of Analysis (CoA), laboratory sample weights (e.g. "4
     samples of 2 kg") are NOT shipment cargo weights: leave shipment
     `total_packages`, `net_weight`, `gross_weight` as `null` on a CoA and
     extract the analysed `goods` lots (`lot_number`, `description`).
   - On Bills of Lading where weights/packages are listed per container rather
     than per SKU, populate `container_details` with each container's
     `container_number`, `seal_number`, `package_count`, `net_weight`,
     `gross_weight`, `weight_unit`, and populate `goods` with the stated cargo
     description/HS code lines.
   - For bilingual product descriptions with a separate packaging sub-line
     (e.g., line 1 French name, line 2 English name, line 3 "Carton 5 kg"),
     format `description` cleanly as "<French name> / <English name>" when
     both languages are printed on separate lines, or as printed otherwise.
   - Use `null` for any field not present in the document. Never invent values.
   - Set `field_confidence` (0.0 to 1.0) for extracted fields; lower confidence
     (e.g. 0.70-0.88) when text is partly obscured by a stamp or scan noise.

Return a JSON object with exact top-level key `"documents"`, where each item
contains:
- `"extraction"`: DocumentExtraction fields (`file`, `pages`, `document_type`
  one of ["commercial_invoice","packing_list","bill_of_lading",
  "certificate_of_origin","certificate_of_analysis","other"],
  `document_number`, `document_date` as YYYY-MM-DD, `exporter` {"name",
  "address", "country"}, `consignee` {"name", "address", "country"},
  `invoice_numbers`, `purchase_order_numbers`, `incoterms` 3-letter code or
  null, `currency` ISO-4217 or null, `total_amount`, `container_numbers`,
  `mbl_number`, `carrier_name`, `vessel_name`, `voyage_number`,
  `port_of_loading`, `port_of_loading_code`, `port_of_discharge`,
  `port_of_discharge_code`, `country_of_origin`, `total_packages`,
  `package_type`, `net_weight`, `gross_weight`, `weight_unit`, `goods`
  [{"reference", "description", "hs_code", "lot_number", "container_number",
  "package_count", "package_type", "quantity_pieces", "unit_price",
  "total_price", "net_weight", "gross_weight", "weight_unit"}],
  `missing_fields`, `field_confidence` as object {field: 0..1})
- `"container_details"`: array of `{container_number, seal_number,
  package_count, net_weight, gross_weight, weight_unit}` for any per-container
  breakdown stated on the document.
"""


class ExtractionBackend(Protocol):
    """Swappable perception interface so unit tests mock engines and prod swaps providers."""

    def extract_file(
        self, path: Path, tenant_id: str
    ) -> tuple[list[ExtractedDocument], ExtractionRunUsage]: ...


class TenantExtractionCache:
    """Content-addressed disk cache strictly partitioned by tenant_id (ADR-003)."""

    def __init__(
        self,
        cache_root: Path = DEFAULT_CACHE_DIR,
        *,
        engine_tag: str = EXTRACTOR_CACHE_VERSION,
    ) -> None:
        self.cache_root = cache_root
        self.engine_tag = engine_tag

    def _entry_path(self, tenant_id: str, file_sha256: str) -> Path:
        safe_tenant = validate_tenant_id(tenant_id)
        return self.cache_root / safe_tenant / f"{file_sha256}_{self.engine_tag}.json"

    def get(
        self, tenant_id: str, file_sha256: str, current_file_name: str
    ) -> tuple[list[ExtractedDocument], ExtractionRunUsage] | None:
        path = self._entry_path(tenant_id, file_sha256)
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("tenant_id") != tenant_id:
            raise TenantIsolationError(
                f"Cache tenant mismatch: expected {tenant_id!r}, got {payload.get('tenant_id')!r}"
            )
        docs = [ExtractedDocument.model_validate(item) for item in payload["documents"]]
        # Keep file basename aligned with current file path if content-identical file was renamed
        for doc in docs:
            doc.extraction.file = current_file_name
        usage = ExtractionRunUsage.model_validate(
            payload.get(
                "cached_usage",
                {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0},
            )
        )
        return docs, usage

    def put(
        self,
        tenant_id: str,
        file_sha256: str,
        docs: list[ExtractedDocument],
        usage: ExtractionRunUsage,
    ) -> Path:
        path = self._entry_path(tenant_id, file_sha256)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tenant_id": tenant_id,
            "file_sha256": file_sha256,
            "version": EXTRACTOR_CACHE_VERSION,
            "cached_usage": usage.model_dump(mode="json"),
            "documents": [d.model_dump(mode="json") for d in docs],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path


def _clean_ref_code(code: str) -> str:
    """Remove accidental OCR spaces around hyphens in invoice/PO numbers."""
    return re.sub(r"\s*-\s*", "-", code.strip())


_PACKAGE_TYPE_MAP: dict[str, str] = {
    "ctn": "CTN",
    "ctns": "CTN",
    "carton": "CTN",
    "cartons": "CTN",
    "box": "BOX",
    "boxes": "BOX",
    "plt": "PLT",
    "pallet": "PLT",
    "pallets": "PLT",
    "bag": "BAG",
    "bags": "BAG",
}


def _normalise_package_type(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    return _PACKAGE_TYPE_MAP.get(s.lower(), s.upper())


_WEIGHT_UNIT_MAP: dict[str, str] = {
    "kg": "KG",
    "kgs": "KG",
    "kilogram": "KG",
    "kilograms": "KG",
    "kilogrammes": "KG",
    "lb": "LB",
    "lbs": "LB",
    "pound": "LB",
    "pounds": "LB",
    "mt": "MT",
    "t": "MT",
    "tonne": "MT",
    "tonnes": "MT",
}


def _coerce_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return float(val)
    cleaned = re.sub(r"[A-Za-z€$£]+", "", str(val)).strip()
    if not cleaned:
        return None
    return parse_local_number(cleaned)


def _coerce_int(val: Any) -> int | None:
    num = _coerce_float(val)
    return int(round(num)) if num is not None else None


def _coerce_weight_unit(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if not s:
        return None
    return _WEIGHT_UNIT_MAP.get(s, s.upper() if s.upper() in {"KG", "LB", "MT"} else None)


def _maybe_repair_thousandfold_kg(
    weight: float | None,
    package_count: int | None,
    package_type: str | None,
    weight_unit: str | None,
    field_name: str,
    page: int,
    notes: list[NormalizationNote],
) -> float | None:
    """Repair 1000x KG inflation when a VLM strips '.000' / ',000' 3-decimal gram suffixes."""
    if (
        weight is None
        or package_count is None
        or package_count <= 0
        or (weight_unit or "").upper() != "KG"
        or (package_type or "CTN").upper() not in {"CTN", "BOX", "BAG"}
    ):
        return weight
    per_pkg = weight / package_count
    scaled_per_pkg = (weight / 1000.0) / package_count
    if per_pkg > 1500.0 and 0.5 <= scaled_per_pkg <= 120.0:
        repaired = round(weight / 1000.0, 3)
        notes.append(
            NormalizationNote(
                field_name=field_name,
                raw_value=str(weight),
                normalised_value=str(repaired),
                reason=(
                    f"Repaired 1000x 3-decimal KG scale ({weight} -> {repaired} KG across "
                    f"{package_count} {package_type or 'CTN'})."
                ),
                page=page,
            )
        )
        return repaired
    return weight


def compute_missing_fields(doc: DocumentExtraction) -> list[str]:
    """Deterministically compute expected-but-missing fields for a given document_type."""
    expected = EXPECTED_FIELDS_BY_DOC_TYPE.get(doc.document_type, ())
    missing: list[str] = []
    for field_name in expected:
        val = getattr(doc, field_name, None)
        if val is None or val == [] or (isinstance(val, Party) and not val.name):
            missing.append(field_name)
    return missing


def postprocess_extracted_documents(
    raw_items: list[dict[str, Any]],
    *,
    file_name: str,
    file_sha256: str,
    sheet_discrepancies: list[SheetDiscrepancy],
    document_schema: dict[str, Any],
) -> list[ExtractedDocument]:
    """Apply deterministic code/date/container/piece rules and validate against JSON Schema."""
    results: list[ExtractedDocument] = []
    for raw in raw_items:
        ext_dict = dict(raw.get("extraction", raw))
        ext_dict["file"] = file_name
        if isinstance(ext_dict.get("pages"), int):
            ext_dict["pages"] = [ext_dict["pages"]]
        elif not ext_dict.get("pages"):
            ext_dict["pages"] = [1]

        raw_dt = str(ext_dict.get("document_type") or "other").strip().lower().replace(" ", "_")
        dt_aliases = {
            "invoice": "commercial_invoice",
            "facture": "commercial_invoice",
            "facture_commerciale": "commercial_invoice",
            "bol": "bill_of_lading",
            "bl": "bill_of_lading",
            "coo": "certificate_of_origin",
            "coa": "certificate_of_analysis",
        }
        raw_dt = dt_aliases.get(raw_dt, raw_dt)
        valid_dts = {
            "commercial_invoice",
            "packing_list",
            "bill_of_lading",
            "certificate_of_origin",
            "certificate_of_analysis",
            "other",
        }
        if (
            raw_dt == "other"
            and ext_dict.get("total_amount") is not None
            and ext_dict.get("currency")
        ):
            raw_dt = "commercial_invoice"
        ext_dict["document_type"] = raw_dt if raw_dt in valid_dts else "other"

        notes: list[NormalizationNote] = []
        first_page = (ext_dict.get("pages") or [1])[0]

        if ext_dict.get("document_date"):
            ext_dict["document_date"] = parse_date_iso(str(ext_dict["document_date"]))

        for party_key in ("exporter", "consignee"):
            party = ext_dict.get(party_key)
            if isinstance(party, dict):
                p_clean = {
                    "name": party.get("name"),
                    "address": party.get("address"),
                    "country": party.get("country")
                    or party.get("country_iso_2")
                    or party.get("country_code"),
                }
                if p_clean["country"]:
                    p_clean["country"] = normalise_country_code(str(p_clean["country"]))
                ext_dict[party_key] = p_clean
            elif isinstance(party, str) and party.strip():
                ext_dict[party_key] = {"name": party.strip(), "address": None, "country": None}

        raw_carrier = ext_dict.get("carrier_name")
        if isinstance(raw_carrier, str) and raw_carrier.strip():
            exp_n = (ext_dict.get("exporter") or {}).get("name")
            cons_n = (ext_dict.get("consignee") or {}).get("name")
            ves_n = ext_dict.get("vessel_name")
            same_as_vessel = isinstance(ves_n, str) and (
                raw_carrier.strip().upper() == ves_n.strip().upper()
            )
            if (
                same_as_vessel
                or is_customs_broker_entity(raw_carrier)
                or entities_equal(raw_carrier, exp_n)
                or entities_equal(raw_carrier, cons_n)
            ):
                notes.append(
                    NormalizationNote(
                        field_name="carrier_name",
                        raw_value=raw_carrier,
                        normalised_value="null",
                        reason=(
                            f"Cleared non-carrier value {raw_carrier!r} from carrier_name "
                            "(vessel name, customs broker, or cargo party, not shipping line)."
                        ),
                        page=first_page,
                    )
                )
                ext_dict["carrier_name"] = None

        raw_mbl = ext_dict.get("mbl_number")
        vessel_n = ext_dict.get("vessel_name")
        if (
            isinstance(raw_mbl, str)
            and isinstance(vessel_n, str)
            and vessel_n.strip()
            and vessel_n.strip().upper() in raw_mbl.upper()
        ):
            ext_dict["mbl_number"] = None

        raw_voy = ext_dict.get("voyage_number")
        if isinstance(raw_voy, str) and raw_voy.strip():
            ext_dict["voyage_number"] = re.sub(
                r"^(?:VOY(?:AGE)?|V)[.\s:-]+", "", raw_voy.strip(), flags=re.IGNORECASE
            ).strip()

        if ext_dict.get("country_of_origin"):
            ext_dict["country_of_origin"] = normalise_country_code(ext_dict["country_of_origin"])

        ext_dict["port_of_loading_code"] = infer_unlocode(
            ext_dict.get("port_of_loading"), ext_dict.get("port_of_loading_code")
        )
        ext_dict["port_of_discharge_code"] = infer_unlocode(
            ext_dict.get("port_of_discharge"), ext_dict.get("port_of_discharge_code")
        )

        ext_dict["invoice_numbers"] = [
            _clean_ref_code(x) for x in (ext_dict.get("invoice_numbers") or []) if x
        ]
        ext_dict["purchase_order_numbers"] = [
            _clean_ref_code(x) for x in (ext_dict.get("purchase_order_numbers") or []) if x
        ]
        if ext_dict.get("document_number"):
            ext_dict["document_number"] = _clean_ref_code(str(ext_dict["document_number"]))
        if (
            ext_dict["document_type"] == "commercial_invoice"
            and ext_dict.get("document_number")
            and not ext_dict["invoice_numbers"]
        ):
            ext_dict["invoice_numbers"] = [ext_dict["document_number"]]

        if ext_dict.get("incoterms"):
            m_inco = re.match(r"^\s*([A-Za-z]{3})\b", str(ext_dict["incoterms"]))
            if m_inco:
                ext_dict["incoterms"] = m_inco.group(1).upper()

        if ext_dict.get("package_type"):
            ext_dict["package_type"] = _normalise_package_type(str(ext_dict["package_type"]))

        ext_dict["total_amount"] = _coerce_float(ext_dict.get("total_amount"))
        ext_dict["total_packages"] = _coerce_int(ext_dict.get("total_packages"))
        ext_dict["net_weight"] = _coerce_float(ext_dict.get("net_weight"))
        ext_dict["gross_weight"] = _coerce_float(ext_dict.get("gross_weight"))
        ext_dict["weight_unit"] = _coerce_weight_unit(ext_dict.get("weight_unit"))

        # Non-invoice transport/packing docs without a currency have no monetary total_amount
        if (
            ext_dict["document_type"] != "commercial_invoice"
            and not ext_dict.get("currency")
            and ext_dict["total_amount"] is not None
        ):
            ext_dict["total_amount"] = None

        norm_containers: list[str] = []
        for raw_c in ext_dict.get("container_numbers") or []:
            norm_c, note = normalise_container_number(str(raw_c))
            if norm_c not in norm_containers:
                norm_containers.append(norm_c)
            if note:
                notes.append(
                    NormalizationNote(
                        field_name="container_numbers",
                        raw_value=str(raw_c),
                        normalised_value=norm_c,
                        reason=note,
                        page=first_page,
                    )
                )
        ext_dict["container_numbers"] = norm_containers

        doc_type = ext_dict.get("document_type", "other")
        norm_goods: list[ExtractedGoodLine] = []
        for idx, g_raw in enumerate(ext_dict.get("goods") or []):
            g = dict(g_raw)
            if g.get("container_number"):
                nc, cnote = normalise_container_number(str(g["container_number"]))
                g["container_number"] = nc
                if cnote:
                    notes.append(
                        NormalizationNote(
                            field_name=f"goods[{idx}].container_number",
                            raw_value=str(g_raw["container_number"]),
                            normalised_value=nc,
                            reason=cnote,
                            page=first_page,
                        )
                    )
            if g.get("package_type"):
                g["package_type"] = _normalise_package_type(str(g["package_type"]))
            g["package_count"] = _coerce_int(g.get("package_count"))
            g["quantity_pieces"] = _coerce_int(g.get("quantity_pieces"))
            g["unit_price"] = _coerce_float(g.get("unit_price"))
            g["total_price"] = _coerce_float(g.get("total_price"))
            g["net_weight"] = _coerce_float(g.get("net_weight"))
            g["gross_weight"] = _coerce_float(g.get("gross_weight"))
            g["weight_unit"] = _coerce_weight_unit(g.get("weight_unit")) or ext_dict.get(
                "weight_unit"
            )
            g["net_weight"] = _maybe_repair_thousandfold_kg(
                g["net_weight"],
                g["package_count"],
                g.get("package_type") or ext_dict.get("package_type"),
                g["weight_unit"],
                f"goods[{idx}].net_weight",
                first_page,
                notes,
            )
            g["gross_weight"] = _maybe_repair_thousandfold_kg(
                g["gross_weight"],
                g["package_count"],
                g.get("package_type") or ext_dict.get("package_type"),
                g["weight_unit"],
                f"goods[{idx}].gross_weight",
                first_page,
                notes,
            )
            if doc_type in {"commercial_invoice", "packing_list"} and g.get("reference"):
                g["quantity_pieces"] = compute_pieces(
                    g.get("reference"), g.get("package_count"), None
                )
            g_filtered = {k: v for k, v in g.items() if k in ExtractedGoodLine.model_fields}
            norm_goods.append(ExtractedGoodLine.model_validate(g_filtered))
        ext_dict["goods"] = [g.model_dump(mode="json") for g in norm_goods]
        if (
            ext_dict.get("total_packages") is not None
            and not ext_dict.get("package_type")
            and norm_goods
            and norm_goods[0].package_type
        ):
            ext_dict["package_type"] = norm_goods[0].package_type

        # Repair pallet-count vs carton-count column slip when all goods lines report CTN counts
        if (
            ext_dict.get("package_type") == "CTN"
            and ext_dict.get("total_packages") is not None
            and norm_goods
            and all(g.package_count is not None and g.package_type == "CTN" for g in norm_goods)
        ):
            line_ctn_sum = sum(g.package_count or 0 for g in norm_goods)
            if line_ctn_sum > 0 and ext_dict["total_packages"] <= line_ctn_sum // 10:
                notes.append(
                    NormalizationNote(
                        field_name="total_packages",
                        raw_value=str(ext_dict["total_packages"]),
                        normalised_value=str(line_ctn_sum),
                        reason=(
                            f"Replaced pallet-column total ({ext_dict['total_packages']}) with "
                            f"sum of line-item carton counts ({line_ctn_sum} CTN)."
                        ),
                        page=first_page,
                    )
                )
                ext_dict["total_packages"] = line_ctn_sum

        ext_dict["net_weight"] = _maybe_repair_thousandfold_kg(
            ext_dict["net_weight"],
            ext_dict["total_packages"],
            ext_dict.get("package_type"),
            ext_dict["weight_unit"],
            "net_weight",
            first_page,
            notes,
        )
        ext_dict["gross_weight"] = _maybe_repair_thousandfold_kg(
            ext_dict["gross_weight"],
            ext_dict["total_packages"],
            ext_dict.get("package_type"),
            ext_dict["weight_unit"],
            "gross_weight",
            first_page,
            notes,
        )

        fc = ext_dict.get("field_confidence")
        if isinstance(fc, (int, float)):
            ext_dict["field_confidence"] = {"overall": max(0.0, min(1.0, float(fc)))}
        elif isinstance(fc, dict):
            ext_dict["field_confidence"] = {
                str(k): max(0.0, min(1.0, float(v)))
                for k, v in fc.items()
                if isinstance(v, (int, float))
            }
        else:
            ext_dict["field_confidence"] = {}

        ext_filtered = {k: v for k, v in ext_dict.items() if k in DocumentExtraction.model_fields}
        extraction = DocumentExtraction.model_validate(ext_filtered)
        extraction.missing_fields = compute_missing_fields(extraction)

        serialized = extraction.model_dump(mode="json")
        try:
            jsonschema.validate(instance=serialized, schema=document_schema)
        except jsonschema.ValidationError as exc:
            raise SchemaValidationError(
                f"DocumentExtraction failed schema validation for {file_name}: {exc.message}"
            ) from exc

        container_details: list[ExtractedContainerDetail] = []
        for c_raw in raw.get("container_details") or []:
            cd = dict(c_raw)
            if cd.get("container_number"):
                cd["container_number"], _ = normalise_container_number(str(cd["container_number"]))
                cd["package_count"] = _coerce_int(cd.get("package_count"))
                cd["net_weight"] = _coerce_float(cd.get("net_weight"))
                cd["gross_weight"] = _coerce_float(cd.get("gross_weight"))
                cd["weight_unit"] = _coerce_weight_unit(cd.get("weight_unit"))
                cd_filtered = {
                    k: v for k, v in cd.items() if k in ExtractedContainerDetail.model_fields
                }
                container_details.append(ExtractedContainerDetail.model_validate(cd_filtered))

        results.append(
            ExtractedDocument(
                extraction=extraction,
                file_sha256=file_sha256,
                container_details=container_details,
                sheet_discrepancies=list(sheet_discrepancies),
                normalisation_notes=notes,
                provenance=dict(raw.get("provenance") or {}),
            )
        )
    return results


def _strip_json_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


class RoutedVLMExtractor:
    """Production hybrid extractor: local intake + tenant cache + multi-provider VLM API."""

    def __init__(
        self,
        document_schema: dict[str, Any],
        *,
        cache: TenantExtractionCache | None = None,
        use_cache: bool = True,
        allow_local_fallback: bool = True,
        timeout_seconds: float = 90.0,
    ) -> None:
        load_dotenv()
        self.document_schema = document_schema
        self.cache = cache or TenantExtractionCache()
        self.use_cache = use_cache
        self.allow_local_fallback = allow_local_fallback
        self.timeout_seconds = timeout_seconds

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
        raw_docs, usage = self._call_configured_provider(prepared)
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

    def _call_configured_provider(
        self, prepared: PreparedFile
    ) -> tuple[list[dict[str, Any]], ExtractionRunUsage]:
        if os.environ.get("LLM_BASE_URL") and os.environ.get("LLM_API_KEY"):
            return self._call_openai_compatible(
                prepared,
                base_url=os.environ["LLM_BASE_URL"].rstrip("/"),
                api_key=os.environ["LLM_API_KEY"],
                model=os.environ.get("LLM_MODEL", "gpt-4.1"),
            )
        if os.environ.get("OPENAI_API_KEY"):
            return self._call_openai_compatible(
                prepared,
                base_url="https://api.openai.com/v1",
                api_key=os.environ["OPENAI_API_KEY"],
                model=os.environ.get("OPENAI_MODEL", "gpt-4.1"),
            )
        gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if gemini_key:
            return self._call_gemini(
                prepared,
                api_key=gemini_key,
                model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            )
        if os.environ.get("ANTHROPIC_API_KEY"):
            return self._call_anthropic(
                prepared,
                api_key=os.environ["ANTHROPIC_API_KEY"],
                model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
            )
        if self.allow_local_fallback:
            from citebase.local_extractors import is_mlx_available, run_mlx_vlm_on_prepared

            if is_mlx_available():
                return run_mlx_vlm_on_prepared(prepared)
        raise ConfigurationError(
            f"Uncached file {prepared.file_name!r} (sha256={prepared.sha256[:12]}...) requires an "
            "LLM provider API key (OPENAI_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY, or "
            "LLM_BASE_URL + LLM_API_KEY) or optional local MLX-VLM (`uv sync --extra local`)."
        )

    def _build_user_prompt_text(self, prepared: PreparedFile) -> str:
        parts = [
            f"File name: {prepared.file_name}",
            f"Total non-empty pages/sheets: {len(prepared.pages)}",
        ]
        if prepared.skipped_sheets:
            parts.append(f"Empty sheets skipped: {prepared.skipped_sheets}")
        for page in prepared.pages:
            header = f"\n--- Page/Sheet {page.index} ({page.kind}) ---"
            parts.append(header)
            if page.text:
                parts.append(page.text)
        return "\n".join(parts)

    def _call_openai_compatible(
        self, prepared: PreparedFile, *, base_url: str, api_key: str, model: str
    ) -> tuple[list[dict[str, Any]], ExtractionRunUsage]:
        content: list[dict[str, Any]] = [
            {"type": "text", "text": self._build_user_prompt_text(prepared)}
        ]
        for page in prepared.pages:
            if page.image_bytes is not None:
                b64 = base64.b64encode(page.image_bytes).decode("ascii")
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{page.image_mime};base64,{b64}",
                            "detail": "high",
                        },
                    }
                )
        body = {
            "model": model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=body,
            )
            resp.raise_for_status()
            data = resp.json()
        raw_text = data["choices"][0]["message"]["content"]
        parsed = json.loads(_strip_json_fence(raw_text))
        usage_raw = data.get("usage", {})
        in_tok = int(usage_raw.get("prompt_tokens", 0))
        out_tok = int(usage_raw.get("completion_tokens", 0))
        usage = ExtractionRunUsage(
            llm_calls=1,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=estimate_cost_usd(model, in_tok, out_tok),
        )
        return parsed.get("documents", parsed if isinstance(parsed, list) else [parsed]), usage

    def _call_gemini(
        self, prepared: PreparedFile, *, api_key: str, model: str
    ) -> tuple[list[dict[str, Any]], ExtractionRunUsage]:
        parts: list[dict[str, Any]] = [{"text": self._build_user_prompt_text(prepared)}]
        for page in prepared.pages:
            if page.image_bytes is not None:
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": page.image_mime,
                            "data": base64.b64encode(page.image_bytes).decode("ascii"),
                        }
                    }
                )
        body = {
            "systemInstruction": {"parts": [{"text": EXTRACTION_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(url, params={"key": api_key}, json=body)
            resp.raise_for_status()
            data = resp.json()
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(_strip_json_fence(raw_text))
        meta = data.get("usageMetadata", {})
        in_tok = int(meta.get("promptTokenCount", 0))
        out_tok = int(meta.get("candidatesTokenCount", 0))
        usage = ExtractionRunUsage(
            llm_calls=1,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=estimate_cost_usd(model, in_tok, out_tok),
        )
        return parsed.get("documents", parsed if isinstance(parsed, list) else [parsed]), usage

    def _call_anthropic(
        self, prepared: PreparedFile, *, api_key: str, model: str
    ) -> tuple[list[dict[str, Any]], ExtractionRunUsage]:
        content: list[dict[str, Any]] = [
            {"type": "text", "text": self._build_user_prompt_text(prepared)}
        ]
        for page in prepared.pages:
            if page.image_bytes is not None:
                content.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": page.image_mime,
                            "data": base64.b64encode(page.image_bytes).decode("ascii"),
                        },
                    }
                )
        body = {
            "model": model,
            "max_tokens": 4096,
            "temperature": 0,
            "system": EXTRACTION_SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": content}],
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
                json=body,
            )
            resp.raise_for_status()
            data = resp.json()
        raw_text = "".join(b.get("text", "") for b in data.get("content", []))
        parsed = json.loads(_strip_json_fence(raw_text))
        u = data.get("usage", {})
        in_tok = int(u.get("input_tokens", 0))
        out_tok = int(u.get("output_tokens", 0))
        usage = ExtractionRunUsage(
            llm_calls=1,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=estimate_cost_usd(model, in_tok, out_tok),
        )
        return parsed.get("documents", parsed if isinstance(parsed, list) else [parsed]), usage
