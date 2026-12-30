"""Automated proof of per-tenant correction learning, safety gating, and strict isolation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from citebase.config import load_reference_data
from citebase.corrections import CorrectionRecord, TenantCorrectionStore, classify_correction
from citebase.extractors import TenantExtractionCache
from citebase.models import (
    DocumentExtraction,
    ExtractedDocument,
    ExtractedGoodLine,
    ExtractionRunUsage,
    Party,
    TenantIsolationError,
)
from run_scenario import run_scenario


class _MockScenarioBackend:
    """Deterministic mocked ExtractionBackend sharing exporter & SKUs across two tenants."""

    def extract_file(
        self, path: Path, tenant_id: str
    ) -> tuple[list[ExtractedDocument], ExtractionRunUsage]:
        usage = ExtractionRunUsage(
            llm_calls=0, input_tokens=0, output_tokens=0, estimated_cost_usd=0.0
        )
        name = path.name
        if name == "D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf":
            return [
                ExtractedDocument(
                    file_sha256="sha_a01",
                    extraction=DocumentExtraction(
                        file=name,
                        pages=[1],
                        document_type="commercial_invoice",
                        document_number="KAV-INV-2027-0117",
                        exporter=Party(name="KAVARA VALLEY EXPORTS LTD", country="TN"),
                        consignee=Party(name="ALDER AND VINE IMPORTS, INC.", country="US"),
                        currency="USD",
                        total_amount=51060.0,
                        incoterms="CFR",
                        total_packages=2100,
                        net_weight=16800.0,
                        gross_weight=18000.0,
                        weight_unit="KG",
                        goods=[
                            ExtractedGoodLine(
                                reference="KV-OL-2L",
                                package_count=1200,
                                quantity_pieces=1200,
                                total_price=16500.0,
                                net_weight=6000.0,
                                weight_unit="KG",
                            ),
                            ExtractedGoodLine(
                                reference="KV-DT-500",
                                package_count=900,
                                quantity_pieces=10800,
                                total_price=34560.0,
                                net_weight=10800.0,
                                weight_unit="KG",
                            ),
                        ],
                    ),
                )
            ], usage
        if name == "D-02_Invoice_photo_KAV-INV-2027-0121.jpg":
            return [
                ExtractedDocument(
                    file_sha256="sha_a02",
                    extraction=DocumentExtraction(
                        file=name,
                        pages=[1],
                        document_type="commercial_invoice",
                        document_number="KAV-INV-2027-0121",
                        exporter=Party(name="KAVARA VALLEY EXPORTS LTD", country="TN"),
                        consignee=Party(name="ALDER AND VINE IMPORTS, INC.", country="US"),
                        currency="EUR",
                        total_amount=12700.0,
                        total_packages=1000,
                        net_weight=5000.0,
                        gross_weight=5450.0,
                        weight_unit="KG",
                        goods=[
                            ExtractedGoodLine(
                                reference="KV-OL-2L",
                                package_count=1000,
                                quantity_pieces=1000,
                                total_price=None,  # Obscured by stamp before corr-002!
                                net_weight=5000.0,
                                weight_unit="KG",
                            )
                        ],
                        missing_fields=["incoterms"],
                        field_confidence={"goods": 0.78},
                    ),
                )
            ], usage
        if name == "D-04_Bill_of_Lading_TRLV8841207_scan.pdf":
            return [
                ExtractedDocument(
                    file_sha256="sha_a04",
                    extraction=DocumentExtraction(
                        file=name,
                        pages=[1],
                        document_type="bill_of_lading",
                        document_number="TRLV8841207",
                        mbl_number="TRLV8841207",
                        exporter=Party(name="KAVARA VALLEY EXPORTS LTD", country="TN"),
                        consignee=Party(name="ALDER AND VINE IMPORTS INC", country="US"),
                        total_packages=3100,
                        net_weight=48060.8,
                        gross_weight=51698.4,
                        weight_unit="LB",
                    ),
                )
            ], usage
        if name.startswith("E-01"):
            return [
                ExtractedDocument(
                    file_sha256="sha_b01",
                    extraction=DocumentExtraction(
                        file=name,
                        pages=[1],
                        document_type="commercial_invoice",
                        document_number="KAV-INV-2027-0130",
                        exporter=Party(name="KAVARA VALLEY EXPORTS LTD", country="TN"),
                        consignee=Party(name="COPPERLINE PROVISIONS LLC", country="US"),
                        currency="USD",
                        total_amount=33220.0,
                        incoterms="CFR",
                        total_packages=1700,
                        net_weight=10600.0,
                        gross_weight=11500.0,
                        weight_unit="KG",
                        goods=[
                            ExtractedGoodLine(
                                reference="KV-OL-2L",
                                package_count=1400,
                                quantity_pieces=1400,
                                total_price=20860.0,
                                net_weight=7000.0,
                                weight_unit="KG",
                            ),
                            ExtractedGoodLine(
                                reference="KV-DT-500",
                                package_count=300,
                                quantity_pieces=3600,
                                total_price=12360.0,
                                net_weight=3600.0,
                                weight_unit="KG",
                            ),
                        ],
                    ),
                )
            ], usage
        return [], usage


def test_scenario_tenant_isolation_and_correction_safety(tmp_path: Path) -> None:
    """Proves alder_vine and copperline never leak corrections across shared exporter/SKUs."""
    ref = load_reference_data()
    summary = run_scenario(
        Path("reference/corrections_scenario.json"),
        tmp_path / "scenario_out",
        reference_data=ref,
        extractor=_MockScenarioBackend(),
    )
    steps = {s["step"]: s for s in summary["steps"]}

    # Step 1: baseline alder_vine has no corrections
    assert steps[1]["applied_corrections"] == []
    assert steps[1]["customer_skus"] == {"KV-OL-2L": None, "KV-DT-500": None}

    # Step 3: alder_vine applies corr-001 + corr-002, skips unverified corr-003
    assert steps[3]["applied_corrections"] == ["corr-001", "corr-002"]
    assert steps[3]["customer_skus"] == {"KV-OL-2L": "AVI-2210", "KV-DT-500": None}
    skipped_ids_s3 = {s["correction_id"]: s["decision"] for s in steps[3]["skipped_corrections"]}
    assert skipped_ids_s3 == {"corr-003": "SKIPPED_UNVERIFIED"}

    # Verify corr-002 filled D-02's null total_price ($13,779.50 USD) without touching D-01
    s3_rec = json.loads(Path(steps[3]["shipment_record_path"]).read_text(encoding="utf-8"))
    dn_br_s3 = next(g for g in s3_rec["shipment_summary"]["goods"] if g["reference"] == "KV-OL-2L")
    assert dn_br_s3["total_price_usd"] == 30279.5  # 16500.00 + 13779.50
    # And D-02's low-confidence NEEDS_REVIEW warning was cleared by verified corr-002
    assert all(m["status"] != "NEEDS_REVIEW" for m in s3_rec["cross_check_metrics"])

    # Step 5: copperline sees ONLY corr-004 (KV-DT-500 -> COP-DATE-500G), never corr-001
    assert steps[5]["applied_corrections"] == ["corr-004"]
    assert steps[5]["customer_skus"] == {"KV-OL-2L": None, "KV-DT-500": "COP-DATE-500G"}

    # Step 6: alder_vine re-run NEVER sees copperline's corr-004 on KV-DT-500!
    assert steps[6]["applied_corrections"] == ["corr-001", "corr-002"]
    assert steps[6]["customer_skus"] == {"KV-OL-2L": "AVI-2210", "KV-DT-500": None}


def test_unsafe_unpinned_price_correction_rejected() -> None:
    """Verified price/weight corrections without a file pin must never become standing rules."""
    bad_standing_price = CorrectionRecord(
        id="corr-unsafe-price",
        tenant_id="alder_vine",
        exporter="Kavara Valley Exports",
        document_type="commercial_invoice",
        file=None,
        field="goods.total_price",
        match={"goods.reference": "KV-OL-2L"},
        value=12700.0,
        verified=True,
    )
    decision, _reason = classify_correction(bad_standing_price)
    assert decision == "SKIPPED_UNSAFE_GENERALISATION"


def test_defense_in_depth_cross_tenant_tamper_raises(tmp_path: Path) -> None:
    """Tampering disk JSON with another tenant's record raises TenantIsolationError."""
    store = TenantCorrectionStore(tmp_path / "store")
    tampered_dir = tmp_path / "store" / "alder_vine"
    tampered_dir.mkdir(parents=True)
    (tampered_dir / "corrections.json").write_text(
        json.dumps(
            [
                {
                    "id": "corr-leak",
                    "tenant_id": "copperline",
                    "document_type": "commercial_invoice",
                    "field": "goods.customer_sku",
                    "value": "SECRET-SKU",
                    "verified": True,
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(TenantIsolationError):
        store.load_tenant_corrections("alder_vine")


def test_extraction_cache_partitioned_by_tenant(tmp_path: Path) -> None:
    """Identical file SHA-256 cached by alder_vine is invisible to copperline."""
    cache = TenantExtractionCache(tmp_path / "cache")
    doc = ExtractedDocument(
        file_sha256="same_hash_123",
        extraction=DocumentExtraction(file="inv.pdf", pages=[1], document_type="other", goods=[]),
    )
    cache.put("alder_vine", "same_hash_123", [doc], ExtractionRunUsage())
    assert cache.get("alder_vine", "same_hash_123", "inv.pdf") is not None
    assert cache.get("copperline", "same_hash_123", "inv.pdf") is None


def test_evaluate_returns_nonzero_when_below_threshold(tmp_path: Path) -> None:
    """Proves evaluate() exits non-zero (1) when accuracy drops below threshold."""
    from evaluate import evaluate

    bad_pred = json.loads(Path("golden/D-01.json").read_text(encoding="utf-8"))
    bad_pred["total_amount"] = 999999.0
    bad_pred["total_packages"] = 1
    bad_pred["net_weight"] = 1.0
    (tmp_path / "D-01_bad.json").write_text(json.dumps(bad_pred), encoding="utf-8")

    # Missing E-01 and E-02 + wrong D-01 values -> must return exit code 1
    exit_code = evaluate(tmp_path, Path("golden"), threshold=0.95)
    assert exit_code == 1
    from citebase.deterministic import DeterministicExtractor
    from run import process_shipment

    pred_dir = tmp_path / "pred"
    for tenant, packet in (("alder_vine", "packet_alder"), ("copperline", "packet_copper")):
        process_shipment(
            tenant_id=tenant,
            shipment_dir=Path("documents") / packet,
            out_dir=pred_dir,
            extractor=DeterministicExtractor(),
        )
    assert evaluate(pred_dir, Path("golden"), threshold=0.95) == 0
