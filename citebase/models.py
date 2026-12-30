"""Typed domain models, JSON-schema contracts, and explicit typed exceptions."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class CitebaseError(Exception):
    """Base exception for all Citebase domain and pipeline errors."""


class ConfigurationError(CitebaseError):
    """Raised when required environment variables or reference files are missing."""


class TenantIsolationError(CitebaseError):
    """Raised on invalid tenant_id or cross-tenant access attempt."""


class SchemaValidationError(CitebaseError):
    """Raised when an extraction or shipment record violates its JSON schema."""


DocumentType = Literal[
    "commercial_invoice",
    "packing_list",
    "bill_of_lading",
    "certificate_of_origin",
    "certificate_of_analysis",
    "other",
]
WeightUnit = Literal["KG", "LB", "MT"]
CrossCheckStatus = Literal["MATCH", "MISMATCH", "MISSING", "CORRECTED", "NEEDS_REVIEW"]
Severity = Literal["CRITICAL", "WARNING", "INFO"]


class Party(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    address: str | None = None
    country: str | None = None


class ExtractedGoodLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference: str | None = None
    description: str | None = None
    hs_code: str | None = None
    lot_number: str | None = None
    container_number: str | None = None
    package_count: int | None = None
    package_type: str | None = None
    quantity_pieces: int | None = None
    unit_price: float | None = None
    total_price: float | None = None
    net_weight: float | None = None
    gross_weight: float | None = None
    weight_unit: WeightUnit | None = None


class DocumentExtraction(BaseModel):
    """Strict representation of reference/schemas/document_extraction.schema.json."""

    model_config = ConfigDict(extra="forbid")

    file: str
    pages: list[int]
    document_type: DocumentType
    document_number: str | None = None
    document_date: str | None = None
    exporter: Party | None = None
    consignee: Party | None = None
    invoice_numbers: list[str] = Field(default_factory=list)
    purchase_order_numbers: list[str] = Field(default_factory=list)
    incoterms: str | None = None
    currency: str | None = None
    total_amount: float | None = None
    container_numbers: list[str] = Field(default_factory=list)
    mbl_number: str | None = None
    carrier_name: str | None = None
    vessel_name: str | None = None
    voyage_number: str | None = None
    port_of_loading: str | None = None
    port_of_loading_code: str | None = None
    port_of_discharge: str | None = None
    port_of_discharge_code: str | None = None
    country_of_origin: str | None = None
    total_packages: int | None = None
    package_type: str | None = None
    net_weight: float | None = None
    gross_weight: float | None = None
    weight_unit: WeightUnit | None = None
    goods: list[ExtractedGoodLine] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    field_confidence: dict[str, float] = Field(default_factory=dict)


class ExtractedContainerDetail(BaseModel):
    """Internal container-level breakdown captured during perception (ADR-002)."""

    model_config = ConfigDict(extra="forbid")

    container_number: str
    seal_number: str | None = None
    package_count: int | None = None
    net_weight: float | None = None
    gross_weight: float | None = None
    weight_unit: WeightUnit | None = None


class SheetDiscrepancy(BaseModel):
    """Intra-workbook discrepancy detected deterministically across Excel sheets."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    primary_sheet: str
    primary_cell: str
    primary_value: float
    secondary_sheet: str
    secondary_cell: str
    secondary_value: float
    unit: str | None = None


class NormalizationNote(BaseModel):
    """Deterministic repair/normalisation note recorded during post-processing."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    raw_value: str
    normalised_value: str
    reason: str
    page: int | None = None


class ExtractedDocument(BaseModel):
    """Internal envelope combining schema-strict DocumentExtraction + rich metadata."""

    model_config = ConfigDict(extra="forbid")

    extraction: DocumentExtraction
    file_sha256: str
    container_details: list[ExtractedContainerDetail] = Field(default_factory=list)
    sheet_discrepancies: list[SheetDiscrepancy] = Field(default_factory=list)
    normalisation_notes: list[NormalizationNote] = Field(default_factory=list)
    provenance: dict[str, str] = Field(default_factory=dict)


class ExtractionRunUsage(BaseModel):
    """Token and latency accounting for extraction calls."""

    model_config = ConfigDict(extra="forbid")

    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


# --- ShipmentRecord models matching reference/schemas/shipment_record.schema.json ---


class PortsAndDestination(BaseModel):
    model_config = ConfigDict(extra="forbid")

    port_of_loading: str | None = None
    port_of_loading_code: str | None = None
    port_of_discharge: str | None = None
    port_of_discharge_code: str | None = None


class InvoiceSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invoice_number: str
    invoice_date: str | None = None
    currency: str
    total_amount: float
    total_amount_usd: float
    incoterms: str | None = None


class ContainerSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    container_number: str
    seal_number: str | None = None
    package_count: int | None = None
    net_weight_kg: float | None = None
    gross_weight_kg: float | None = None


class ShipmentGoodSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference: str
    customer_sku: str | None = None
    description: str | None = None
    package_count: int
    quantity_pieces: int | None = None
    net_weight_kg: float | None = None
    gross_weight_kg: float | None = None
    total_price_usd: float | None = None


class DocumentRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_type: str
    file: str
    pages: list[int]
    document_number: str | None = None


class ShipmentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mbl_number: str | None = None
    carrier_name: str | None = None
    vessel_name: str | None = None
    voyage_number: str | None = None
    exporter: Party | None = None
    consignee: Party | None = None
    ports_and_destination: PortsAndDestination
    country_of_origin: str | None = None
    invoices: list[InvoiceSummary] = Field(default_factory=list)
    containers: list[ContainerSummary] = Field(default_factory=list)
    total_packages: int | None = None
    net_weight_kg: float | None = None
    gross_weight_kg: float | None = None
    total_amount_usd: float | None = None
    goods: list[ShipmentGoodSummary] = Field(default_factory=list)
    documents: list[DocumentRef] = Field(default_factory=list)


class MetricSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str
    page: int | None = None
    document_type: str
    value: Any = None


class CrossCheckMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_name: str
    status: CrossCheckStatus
    severity: Severity
    description: str
    sources: list[MetricSource] = Field(default_factory=list)


class RunStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    duration_seconds: float
    llm_calls: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


class ShipmentRecord(BaseModel):
    """Strict representation of reference/schemas/shipment_record.schema.json."""

    model_config = ConfigDict(extra="forbid")

    shipment_id: str
    tenant_id: str
    shipment_summary: ShipmentSummary
    cross_check_metrics: list[CrossCheckMetric] = Field(default_factory=list)
    applied_corrections: list[str] = Field(default_factory=list)
    run_stats: RunStats
