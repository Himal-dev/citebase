"""Central configuration, business-rule tolerances, and reference-file loaders."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REFERENCE_DIR = REPO_ROOT / "reference"
DEFAULT_CACHE_DIR = REPO_ROOT / ".cache" / "extractions"
DEFAULT_STORE_DIR = REPO_ROOT / ".cache" / "tenants"

# Units & piece rules from reference/business_rules.md
LB_TO_KG: float = 0.45359237
MT_TO_KG: float = 1000.0
DEFAULT_PIECES_PER_CARTON: int = 1
PIECES_PER_CARTON_BY_REF: dict[str, int] = {
    "KV-DT-500": 12,
}

# Reconciliation tolerances from reference/business_rules.md
WEIGHT_REL_TOLERANCE: float = 0.005
WEIGHT_MIN_ABS_TOLERANCE_KG: float = 5.0
AMOUNT_SAME_CURRENCY_TOLERANCE: Decimal = Decimal("0.01")
AMOUNT_USD_TOLERANCE: Decimal = Decimal("0.05")
USD_QUANTIZE: Decimal = Decimal("0.01")

# Intake, confidence & evaluation thresholds
DIGITAL_PDF_MIN_CHARS: int = 50
PDF_RENDER_DPI: int = 200
LOW_CONFIDENCE_THRESHOLD: float = 0.80
DEFAULT_ACCURACY_THRESHOLD: float = 0.95
TENANT_ID_PATTERN: re.Pattern[str] = re.compile(r"^[a-zA-Z0-9_-]+$")
EXTRACTOR_CACHE_VERSION: str = "v1"

# Expected fields per document_type for deterministic missing_fields reporting
EXPECTED_FIELDS_BY_DOC_TYPE: dict[str, tuple[str, ...]] = {
    "commercial_invoice": (
        "document_number",
        "document_date",
        "exporter",
        "consignee",
        "incoterms",
        "currency",
        "total_amount",
        "goods",
    ),
    "packing_list": (
        "document_number",
        "document_date",
        "exporter",
        "consignee",
        "total_packages",
        "net_weight",
        "gross_weight",
        "goods",
    ),
    "bill_of_lading": (
        "document_number",
        "document_date",
        "exporter",
        "consignee",
        "mbl_number",
        "carrier_name",
        "vessel_name",
        "port_of_loading",
        "port_of_discharge",
        "container_numbers",
        "total_packages",
        "gross_weight",
    ),
    "certificate_of_origin": (
        "document_number",
        "document_date",
        "exporter",
        "consignee",
        "country_of_origin",
        "goods",
    ),
    "certificate_of_analysis": (
        "document_number",
        "document_date",
        "goods",
    ),
    "other": (),
}

# Safe standing-rule fields vs instance-only override fields (ADR-003)
STANDING_RULE_ALLOWED_FIELDS: frozenset[str] = frozenset({"goods.customer_sku"})
DOCUMENT_PINNED_ALLOWED_FIELDS: frozenset[str] = frozenset(
    {
        "goods.customer_sku",
        "goods.total_price",
        "goods.unit_price",
        "goods.net_weight",
        "goods.gross_weight",
        "goods.package_count",
        "total_amount",
        "net_weight",
        "gross_weight",
        "total_packages",
        "incoterms",
    }
)

# Estimated token pricing (USD per 1M tokens) for run_stats cost reporting
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "default": (2.00, 8.00),
}


@dataclass(frozen=True)
class ReferenceData:
    """Immutable bundle of exchange rates, tenant registry, and JSON schemas."""

    rates_to_usd: dict[str, Decimal]
    tenants: dict[str, dict[str, Any]]
    document_schema: dict[str, Any]
    shipment_schema: dict[str, Any]


def load_reference_data(reference_dir: Path = DEFAULT_REFERENCE_DIR) -> ReferenceData:
    """Load fixed FX rates, tenant definitions, and JSON schemas from reference/."""
    fx_raw = json.loads((reference_dir / "exchange_rates.json").read_text(encoding="utf-8"))
    rates = {ccy.upper(): Decimal(str(rate)) for ccy, rate in fx_raw["rates_to_usd"].items()}
    tenants_raw = json.loads((reference_dir / "tenants.json").read_text(encoding="utf-8"))
    doc_schema = json.loads(
        (reference_dir / "schemas" / "document_extraction.schema.json").read_text(encoding="utf-8")
    )
    ship_schema = json.loads(
        (reference_dir / "schemas" / "shipment_record.schema.json").read_text(encoding="utf-8")
    )
    return ReferenceData(
        rates_to_usd=rates,
        tenants=tenants_raw.get("tenants", {}),
        document_schema=doc_schema,
        shipment_schema=ship_schema,
    )


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD model cost from input/output token counts."""
    in_rate, out_rate = MODEL_PRICING_PER_1M_USD.get(model, MODEL_PRICING_PER_1M_USD["default"])
    cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
    return round(cost, 6)
