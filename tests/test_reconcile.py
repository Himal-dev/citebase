"""Unit tests for scope-aware shipment reconciliation using synthetic/mocked extractions."""

from __future__ import annotations

from citebase.config import load_reference_data
from citebase.models import (
    DocumentExtraction,
    ExtractedContainerDetail,
    ExtractedDocument,
    ExtractedGoodLine,
    Party,
    SheetDiscrepancy,
)
from citebase.reconcile import reconcile_shipment


def _make_doc(**kwargs) -> ExtractedDocument:  # type: ignore[no-untyped-def]
    container_details = kwargs.pop("container_details", [])
    sheet_discrepancies = kwargs.pop("sheet_discrepancies", [])
    ext = DocumentExtraction(**kwargs)
    return ExtractedDocument(
        extraction=ext,
        file_sha256="deadbeef",
        container_details=container_details,
        sheet_discrepancies=sheet_discrepancies,
    )


def test_lb_vs_kg_and_partial_coo_and_coa_samples_no_false_criticals() -> None:
    """Proves LB<->KG, EUR<->USD, partial-invoice COO, and CoA lab samples raise zero CRITICALs."""
    ref = load_reference_data()
    inv1 = _make_doc(
        file="inv1.pdf",
        pages=[1],
        document_type="commercial_invoice",
        document_number="INV-1",
        document_date="2026-10-14",
        exporter=Party(name="Kavara Valley Exports Ltd", country="TN"),
        consignee=Party(name="ALDER AND VINE IMPORTS, INC.", country="US"),
        invoice_numbers=["INV-1"],
        incoterms="CFR",
        currency="USD",
        total_amount=10000.0,
        container_numbers=["TRLU8841201"],
        port_of_discharge_code="USEWR",
        total_packages=500,
        net_weight=5000.0,
        gross_weight=5400.0,
        weight_unit="KG",
        goods=[
            ExtractedGoodLine(
                reference="KV-OL-2L",
                lot_number="L-01",
                package_count=500,
                quantity_pieces=500,
                total_price=10000.0,
                net_weight=5000.0,
                weight_unit="KG",
            )
        ],
    )
    inv2 = _make_doc(
        file="inv2.jpg",
        pages=[1],
        document_type="commercial_invoice",
        document_number="INV-2",
        document_date="2026-10-16",
        exporter=Party(name="Kavara Valley Exp. Ltd", country="TN"),
        consignee=Party(name="ALDER AND VINE IMPORTS INC", country="US"),
        invoice_numbers=["INV-2"],
        incoterms=None,
        currency="EUR",
        total_amount=10000.0,
        container_numbers=["TRLU8841222"],
        port_of_discharge_code="USEWR",
        total_packages=500,
        net_weight=5000.0,
        gross_weight=5400.0,
        weight_unit="KG",
        goods=[
            ExtractedGoodLine(
                reference="KV-OL-2L",
                lot_number="L-02",
                package_count=500,
                quantity_pieces=500,
                total_price=10000.0,
                net_weight=5000.0,
                weight_unit="KG",
            )
        ],
        missing_fields=["incoterms"],
        field_confidence={"goods": 0.78},
    )
    bl = _make_doc(
        file="bl.pdf",
        pages=[1],
        document_type="bill_of_lading",
        document_number="MBL-1",
        mbl_number="MBL-1",
        carrier_name="Carrier Line",
        exporter=Party(name="KAVARA VALLEY EXPORTS LTD", country="TN"),
        consignee=Party(name="ALDER AND VINE IMPORTS INC", country="US"),
        container_numbers=["TRLU8841201", "TRLU8841222"],
        port_of_discharge_code="USEWR",
        total_packages=1000,
        net_weight=22046.2,  # 10,000.0 kg in LB
        gross_weight=23809.9,  # 10,800.0 kg in LB
        weight_unit="LB",
        container_details=[
            ExtractedContainerDetail(
                container_number="TRLU8841201",
                seal_number="S1",
                package_count=500,
                gross_weight=11905.0,
                weight_unit="LB",
            ),
            ExtractedContainerDetail(
                container_number="TRLU8841222",
                seal_number="S2",
                package_count=500,
                gross_weight=11905.0,
                weight_unit="LB",
            ),
        ],
    )
    # COO covers ONLY INV-1 (500 CTN, 5000 kg) -> should MATCH INV-1 and WARN on INV-2
    coo = _make_doc(
        file="coo.pdf",
        pages=[1],
        document_type="certificate_of_origin",
        document_number="COO-1",
        invoice_numbers=["INV-1"],
        container_numbers=["TRLU8841201"],
        total_packages=500,
        net_weight=5000.0,
        gross_weight=5400.0,
        weight_unit="KG",
    )
    # CoA covers both lots L-01 and L-02 with null cargo weights
    coa = _make_doc(
        file="coa.pdf",
        pages=[2, 3],
        document_type="certificate_of_analysis",
        document_number="COA-1",
        goods=[
            ExtractedGoodLine(lot_number="L-01", description="Sample 2kg"),
            ExtractedGoodLine(lot_number="L-02", description="Sample 2kg"),
        ],
    )

    rec = reconcile_shipment(
        shipment_id="ship_test",
        tenant_id="alder_vine",
        extracted_docs=[inv1, inv2, bl, coo, coa],
        reference_data=ref,
    )

    criticals = [m for m in rec.cross_check_metrics if m.severity == "CRITICAL"]
    assert criticals == []
    assert rec.shipment_summary.total_amount_usd == 20850.0  # 10000 USD + 10000*1.085 USD
    assert rec.shipment_summary.total_packages == 1000

    by_field = {m.field_name: m for m in rec.cross_check_metrics}
    assert by_field["coo[COO-1].reconciliation"].status == "MATCH"
    assert by_field["document_coverage.certificate_of_origin"].status == "MISSING"
    assert by_field["document_coverage.certificate_of_origin"].severity == "WARNING"
    assert by_field["commercial_invoice.incoterms"].status == "MISSING"
    assert by_field["commercial_invoice.goods"].status == "NEEDS_REVIEW"
    assert by_field["coa_lot_coverage"].status == "MATCH"


def test_real_weight_mismatch_and_sheet_conflict_trigger_critical() -> None:
    ref = load_reference_data()
    inv = _make_doc(
        file="inv.pdf",
        pages=[1],
        document_type="commercial_invoice",
        document_number="INV-1",
        currency="USD",
        total_amount=5000.0,
        total_packages=750,
        net_weight=7500.0,
        gross_weight=7950.0,
        weight_unit="KG",
        goods=[
            ExtractedGoodLine(
                reference="KV-AL-10K",
                package_count=750,
                net_weight=7500.0,
                total_price=5000.0,
                weight_unit="KG",
            )
        ],
    )
    pl = _make_doc(
        file="pl.xlsx",
        pages=[1, 2],
        document_type="packing_list",
        document_number="PL-1",
        total_packages=750,
        net_weight=7050.0,
        gross_weight=7950.0,
        weight_unit="KG",
        goods=[
            ExtractedGoodLine(
                reference="KV-AL-10K",
                package_count=750,
                net_weight=7050.0,
                gross_weight=7950.0,
                weight_unit="KG",
            )
        ],
        sheet_discrepancies=[
            SheetDiscrepancy(
                field_name="net_weight",
                primary_sheet="PACKING LIST",
                primary_cell="H22",
                primary_value=7050.0,
                secondary_sheet="Detail",
                secondary_cell="F62",
                secondary_value=7500.0,
                unit="KG",
            )
        ],
    )
    rec = reconcile_shipment(
        shipment_id="ship_err",
        tenant_id="alder_vine",
        extracted_docs=[inv, pl],
        reference_data=ref,
    )
    crit_fields = {m.field_name for m in rec.cross_check_metrics if m.severity == "CRITICAL"}
    assert "intra_document.net_weight" in crit_fields
    assert "net_weight_kg" in crit_fields
    assert "goods[KV-AL-10K].net_weight_kg" in crit_fields
    # Canonical shipment net weight prefers corroborated invoice figure (7500 kg)
    assert rec.shipment_summary.net_weight_kg == 7500.0


def test_customs_broker_misclassified_as_carrier_is_cleared_and_logged() -> None:
    """Proves notify-party customs brokers misread as carrier_name are cleared and logged."""
    from citebase.extractors import postprocess_extracted_documents

    ref = load_reference_data()
    # 1. Extraction post-processing clears customs broker -> null + records NormalizationNote
    docs = postprocess_extracted_documents(
        [
            {
                "extraction": {
                    "pages": [1],
                    "document_type": "commercial_invoice",
                    "document_number": "INV-100",
                    "carrier_name": "BAYLINE CUSTOMS BROKERAGE LLC",
                    "currency": "USD",
                    "total_amount": 1000.0,
                    "goods": [],
                }
            }
        ],
        file_name="inv.pdf",
        file_sha256="abc123",
        sheet_discrepancies=[],
        document_schema=ref.document_schema,
    )
    assert docs[0].extraction.carrier_name is None
    assert len(docs[0].normalisation_notes) == 1
    assert docs[0].normalisation_notes[0].field_name == "carrier_name"

    # 2. Reconcile surfaces the auto-normalisation as CORRECTED (INFO) and picks real B/L carrier
    bl = _make_doc(
        file="bl.pdf",
        pages=[1],
        document_type="bill_of_lading",
        document_number="MBL-1",
        mbl_number="MBL-1",
        carrier_name="MERIDIAN ATLANTIC LINE S.A.",
    )
    rec = reconcile_shipment(
        shipment_id="ship_carrier",
        tenant_id="alder_vine",
        extracted_docs=[docs[0], bl],
        reference_data=ref,
    )
    assert rec.shipment_summary.carrier_name == "MERIDIAN ATLANTIC LINE S.A."
    carrier_notes = [m for m in rec.cross_check_metrics if m.field_name == "carrier_name"]
    assert len(carrier_notes) == 1
    assert carrier_notes[0].status == "CORRECTED"
    assert carrier_notes[0].severity == "INFO"
