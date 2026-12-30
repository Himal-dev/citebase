"""Grounding tests: text-layer lines, spreadsheet cells, honest scan handling."""

from __future__ import annotations

from pathlib import Path

from citebase.config import REPO_ROOT, load_reference_data
from citebase.deterministic import DeterministicExtractor
from citebase.grounding import ground_document
from citebase.intake import prepare_file
from evaluate import evaluate
from run import process_shipment
from ui import execute_selection


def _ground_single(rel_path: str, tenant_id: str = "alder_vine"):
    fpath = REPO_ROOT / rel_path
    pf = prepare_file(fpath, render_images=(fpath.suffix.lower() != ".xlsx"))
    docs, _ = DeterministicExtractor().extract_file(fpath, tenant_id)
    return [(d.extraction, ground_document(d.extraction, pf)) for d in docs]


def test_digital_invoice_grounds_to_text_lines() -> None:
    pairs = _ground_single("documents/packet_alder/D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf")
    assert len(pairs) == 1
    _ext, g = pairs[0]
    assert g.grounding_coverage >= 0.85
    assert g.field_evidence["document_number"].is_inferred is False
    assert g.field_evidence["document_number"].bbox is not None
    row0 = g.field_evidence["goods[0].total_price"]
    row1 = g.field_evidence["goods[1].total_price"]
    total = g.field_evidence["total_amount"]
    assert row0.bbox is not None and row1.bbox is not None and total.bbox is not None
    assert row1.bbox.y > row0.bbox.y
    assert total.bbox.y > row1.bbox.y


def test_photo_without_vision_engine_is_flagged_not_invented() -> None:
    """Offline deterministic mode refuses to invent values for a photo."""
    pairs = _ground_single("documents/packet_alder/D-02_Invoice_photo_KAV-INV-2027-0121.jpg")
    assert len(pairs) == 1
    ext, g = pairs[0]
    assert ext.document_type == "other"
    assert ext.total_amount is None
    assert "goods" in ext.missing_fields
    assert g.grounded_fields == 0


def test_multipage_scan_pages_preserved() -> None:
    pairs = _ground_single("documents/packet_alder/D-05_Forwarder_scan_COO_and_CoA.pdf")
    assert len(pairs) == 1
    ext, _g = pairs[0]
    assert ext.pages == [1, 2, 3]
    assert ext.document_number is None


def test_excel_sheet_cell_provenance() -> None:
    pairs = _ground_single("documents/packet_alder/D-03_Packing_List_KAV-PL-2027-0117.xlsx")
    assert len(pairs) == 1
    _ext, g = pairs[0]
    assert g.grounding_coverage >= 0.9
    assert g.field_evidence["document_number"].cell == "PACKING LIST!B2"
    assert g.field_evidence["goods[2].net_weight"].cell == "PACKING LIST!E10"
    assert g.field_evidence["net_weight"].bbox is None


def test_ground_flag_skips_by_default_and_emits_when_enabled(tmp_path: Path) -> None:
    headless = tmp_path / "headless"
    process_shipment(
        tenant_id="copperline",
        shipment_dir=REPO_ROOT / "documents" / "packet_copper",
        out_dir=headless,
        extractor=DeterministicExtractor(),
        include_grounding=False,
    )
    assert not (headless / "packet_copper" / "grounding").exists()

    grounded = tmp_path / "grounded"
    for tenant, packet in (("alder_vine", "packet_alder"), ("copperline", "packet_copper")):
        process_shipment(
            tenant_id=tenant,
            shipment_dir=REPO_ROOT / "documents" / packet,
            out_dir=grounded,
            extractor=DeterministicExtractor(),
            include_grounding=True,
        )
    assert len(list((grounded / "packet_alder" / "grounding").glob("*.grounding.json"))) == 5
    assert len(list((grounded / "packet_copper" / "grounding").glob("*.grounding.json"))) == 2
    assert evaluate(grounded, REPO_ROOT / "golden", threshold=0.95) == 0


def test_short_code_letter_boundary() -> None:
    from citebase.grounding import BoundingBox, OCRSpan, _match_code_span

    spans = [
        OCRSpan(page=1, text="Exporter of record", confidence=0.5,
                bbox=BoundingBox(x=0.1, y=0.05, w=0.4, h=0.02)),
        OCRSpan(page=1, text="EUR12,700.00", confidence=1.0,
                bbox=BoundingBox(x=0.8, y=0.47, w=0.1, h=0.02)),
    ]
    hit = _match_code_span("EUR", spans)
    assert hit is not None and hit.text == "EUR12,700.00"


def test_ui_deterministic_triage_lanes() -> None:
    ref = load_reference_data()
    res = execute_selection(
        {
            "tenant_id": "alder_vine",
            "apply_corrections": True,
            "engines": ["deterministic"],
            "selected_files": [
                {"shipment": "packet_alder",
                 "file": "D-03_Packing_List_KAV-PL-2027-0117.xlsx"}
            ],
        },
        ref,
    )
    comp = res["engine_runs"]["deterministic"]["comparisons"][0]
    assert comp["triage_lane"] == "conflict_hold"
    assert "goods[2].net_weight" in comp["flag_reasons"]


def test_synthetic_packets_present() -> None:
    alder = sorted(p.name for p in (REPO_ROOT / "documents" / "packet_alder").iterdir())
    copper = sorted(p.name for p in (REPO_ROOT / "documents" / "packet_copper").iterdir())
    assert len(alder) == 5 and len(copper) == 2
