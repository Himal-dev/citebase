"""Per-tenant correction store, 3-tier safety gate, and isolated application (ADR-003)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from citebase.config import (
    DEFAULT_STORE_DIR,
    DOCUMENT_PINNED_ALLOWED_FIELDS,
    STANDING_RULE_ALLOWED_FIELDS,
)
from citebase.models import CrossCheckMetric, ExtractedDocument, MetricSource, TenantIsolationError
from citebase.normalise import entities_equal, validate_tenant_id

CorrectionDecision = Literal[
    "STANDING_RULE",
    "DOCUMENT_PINNED",
    "SKIPPED_UNVERIFIED",
    "SKIPPED_UNSAFE_GENERALISATION",
    "SKIPPED_UNSUPPORTED_FIELD",
]


class CorrectionRecord(BaseModel):
    """Schema for a user-submitted correction entry."""

    model_config = ConfigDict(extra="forbid")

    id: str
    tenant_id: str
    exporter: str | None = None
    document_type: str
    file: str | None = None
    file_sha256: str | None = None
    field: str
    match: dict[str, str] = Field(default_factory=dict)
    value: Any
    currency: str | None = None
    weight_unit: str | None = None
    verified: bool = False
    submitted_by: str | None = None
    note: str | None = None


class CorrectionAuditEntry(BaseModel):
    """Decision and human-readable explanation for an evaluated correction."""

    model_config = ConfigDict(extra="forbid")

    correction_id: str
    tenant_id: str
    decision: CorrectionDecision
    applied: bool
    reason: str


def classify_correction(corr: CorrectionRecord) -> tuple[CorrectionDecision, str]:
    """Decide whether a submitted correction is safe to reuse, document-pinned, or unsafe."""
    if not corr.verified:
        who = f" by {corr.submitted_by}" if corr.submitted_by else ""
        return (
            "SKIPPED_UNVERIFIED",
            f"Correction {corr.id} skipped: verified=False{who} "
            f"(unverified user edits are never applied).",
        )

    if corr.file is None:
        if corr.field in STANDING_RULE_ALLOWED_FIELDS:
            return (
                "STANDING_RULE",
                f"Verified standing rule for tenant {corr.tenant_id!r} on {corr.field!r} "
                f"(exporter={corr.exporter!r}, match={corr.match}).",
            )
        return (
            "SKIPPED_UNSAFE_GENERALISATION",
            f"Correction {corr.id} skipped: {corr.field!r} is transaction-specific and "
            "unsafe to generalise across documents without a specific file pin.",
        )

    if corr.field in DOCUMENT_PINNED_ALLOWED_FIELDS:
        return (
            "DOCUMENT_PINNED",
            f"Verified override pinned to file {corr.file!r} for tenant {corr.tenant_id!r}.",
        )

    return (
        "SKIPPED_UNSUPPORTED_FIELD",
        f"Correction {corr.id} skipped: field {corr.field!r} is not in the supported allowlist.",
    )


class TenantCorrectionStore:
    """Tenant-partitioned store (<store_root>/<tenant_id>/corrections.json)."""

    def __init__(self, store_root: Path = DEFAULT_STORE_DIR) -> None:
        self.store_root = store_root

    def _tenant_file(self, tenant_id: str) -> Path:
        safe_tenant = validate_tenant_id(tenant_id)
        return self.store_root / safe_tenant / "corrections.json"

    def load_tenant_corrections(self, tenant_id: str) -> list[CorrectionRecord]:
        path = self._tenant_file(tenant_id)
        if not path.exists():
            return []
        raw_list = json.loads(path.read_text(encoding="utf-8"))
        records = [CorrectionRecord.model_validate(item) for item in raw_list]
        for rec in records:
            if rec.tenant_id != tenant_id:
                raise TenantIsolationError(
                    f"Tenant store violation in {path}: expected {tenant_id!r}, "
                    f"found correction {rec.id!r} for {rec.tenant_id!r}"
                )
        return records

    def submit(self, corrections: list[CorrectionRecord]) -> list[CorrectionAuditEntry]:
        """Persist corrections into their respective per-tenant partitions and return audit log."""
        by_tenant: dict[str, list[CorrectionRecord]] = {}
        audits: list[CorrectionAuditEntry] = []

        for corr in corrections:
            validate_tenant_id(corr.tenant_id)
            by_tenant.setdefault(corr.tenant_id, []).append(corr)
            decision, reason = classify_correction(corr)
            audits.append(
                CorrectionAuditEntry(
                    correction_id=corr.id,
                    tenant_id=corr.tenant_id,
                    decision=decision,
                    applied=False,
                    reason=reason,
                )
            )

        for tid, new_items in by_tenant.items():
            existing = {c.id: c for c in self.load_tenant_corrections(tid)}
            for item in new_items:
                existing[item.id] = item
            path = self._tenant_file(tid)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    [c.model_dump(mode="json") for c in existing.values()],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        return audits

    def apply_for_tenant(
        self,
        *,
        tenant_id: str,
        docs: list[ExtractedDocument],
    ) -> tuple[
        list[ExtractedDocument],
        list[str],
        list[CrossCheckMetric],
        dict[str, str],
        list[CorrectionAuditEntry],
    ]:
        """Apply eligible corrections strictly from `tenant_id`'s store onto deep-copied docs."""
        validate_tenant_id(tenant_id)
        stored = self.load_tenant_corrections(tenant_id)
        cloned_docs = [d.model_copy(deep=True) for d in docs]

        applied_ids: list[str] = []
        metrics: list[CrossCheckMetric] = []
        skus_by_ref: dict[str, str] = {}
        audit_log: list[CorrectionAuditEntry] = []

        for corr in stored:
            if corr.tenant_id != tenant_id:
                raise TenantIsolationError(
                    f"Refusing to evaluate correction {corr.id} ({corr.tenant_id}) for {tenant_id}"
                )
            decision, reason = classify_correction(corr)
            if decision not in ("STANDING_RULE", "DOCUMENT_PINNED"):
                audit_log.append(
                    CorrectionAuditEntry(
                        correction_id=corr.id,
                        tenant_id=tenant_id,
                        decision=decision,
                        applied=False,
                        reason=reason,
                    )
                )
                continue

            matched_sources: list[MetricSource] = []
            for doc in cloned_docs:
                if not _doc_matches_correction(doc, corr, decision):
                    continue
                changed_srcs = _apply_to_document(doc, corr, skus_by_ref)
                matched_sources.extend(changed_srcs)

            if matched_sources:
                applied_ids.append(corr.id)
                metrics.append(
                    CrossCheckMetric(
                        field_name=corr.field,
                        status="CORRECTED",
                        severity="INFO",
                        description=(
                            f"Applied {decision.lower()} {corr.id} for tenant {tenant_id!r}: "
                            f"set {corr.field}={corr.value!r} ({corr.note or reason})"
                        ),
                        sources=matched_sources,
                    )
                )
                audit_log.append(
                    CorrectionAuditEntry(
                        correction_id=corr.id,
                        tenant_id=tenant_id,
                        decision=decision,
                        applied=True,
                        reason=reason,
                    )
                )
            else:
                audit_log.append(
                    CorrectionAuditEntry(
                        correction_id=corr.id,
                        tenant_id=tenant_id,
                        decision=decision,
                        applied=False,
                        reason=f"Eligible ({decision}), but no document in shipment matched scope.",
                    )
                )

        return cloned_docs, applied_ids, metrics, skus_by_ref, audit_log


def _doc_matches_correction(
    doc: ExtractedDocument,
    corr: CorrectionRecord,
    decision: CorrectionDecision,
) -> bool:
    ext = doc.extraction
    if ext.document_type != corr.document_type:
        return False
    if corr.exporter:
        doc_exp = ext.exporter.name if ext.exporter else None
        if not entities_equal(doc_exp, corr.exporter):
            return False
    if decision == "DOCUMENT_PINNED":
        if corr.file_sha256 and doc.file_sha256 != corr.file_sha256:
            return False
        if corr.file and ext.file != corr.file:
            return False
    return True


def _line_matches(match_spec: dict[str, str], ref: str | None, lot: str | None) -> bool:
    for k, expected in match_spec.items():
        if k == "goods.reference" and (ref or "").strip().upper() != expected.strip().upper():
            return False
        if k == "goods.lot_number" and (lot or "").strip().upper() != expected.strip().upper():
            return False
    return True


def _apply_to_document(
    doc: ExtractedDocument,
    corr: CorrectionRecord,
    skus_by_ref: dict[str, str],
) -> list[MetricSource]:
    ext = doc.extraction
    page = ext.pages[0] if ext.pages else 1
    sources: list[MetricSource] = []

    if corr.field == "goods.customer_sku":
        for g in ext.goods:
            if _line_matches(corr.match, g.reference, g.lot_number) and g.reference:
                skus_by_ref[g.reference] = str(corr.value)
                sources.append(
                    MetricSource(
                        file=ext.file,
                        page=page,
                        document_type=ext.document_type,
                        value=f"{g.reference} -> {corr.value}",
                    )
                )
        return sources

    if corr.field.startswith("goods."):
        attr = corr.field.split(".", 1)[1]
        if corr.currency and ext.currency and corr.currency.upper() != ext.currency.upper():
            return []
        for g in ext.goods:
            if _line_matches(corr.match, g.reference, g.lot_number) and hasattr(g, attr):
                setattr(g, attr, corr.value)
                # Verified human confirmation clears low OCR/stamp confidence on goods
                if "goods" in ext.field_confidence:
                    ext.field_confidence["goods"] = 1.0
                sources.append(
                    MetricSource(
                        file=ext.file,
                        page=page,
                        document_type=ext.document_type,
                        value=corr.value,
                    )
                )
        return sources

    if hasattr(ext, corr.field):
        setattr(ext, corr.field, corr.value)
        ext.field_confidence[corr.field] = 1.0
        if corr.field in ext.missing_fields:
            ext.missing_fields.remove(corr.field)
        sources.append(
            MetricSource(
                file=ext.file,
                page=page,
                document_type=ext.document_type,
                value=corr.value,
            )
        )
    return sources
