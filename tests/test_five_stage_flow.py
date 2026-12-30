"""Tests for the 5-stage transparent pipeline: preprocess telemetry, 7-signal gate, and UI duels."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from citebase.config import REPO_ROOT, load_reference_data
from citebase.intake import inspect_intake_document, prepare_file
from citebase.local_extractors import _macos_vision_ocr
from citebase.preprocess import preprocess_page_image
from ui import _get_preview_bytes, execute_selection


def test_preprocess_page_image_reports_before_after_metrics_and_bypasses_digital() -> None:
    """E-02 scan produces rich before/after telemetry; born-digital D-01 bypasses warping."""
    b02_raw = (REPO_ROOT / "documents" / "packet_copper" / "E-02_Packing_List_scan.png").read_bytes()
    enh_bytes, rep = preprocess_page_image(b02_raw, page=1, kind="image")
    assert rep.applied is True
    assert rep.raw_skew_deg is not None and abs(rep.raw_skew_deg) > 0.8
    assert rep.post_skew_deg is not None and abs(rep.post_skew_deg) < 0.35
    assert rep.post_contrast_std is not None and rep.raw_contrast_std is not None
    assert rep.post_contrast_std > rep.raw_contrast_std
    assert rep.post_sharpness_lap is not None and rep.raw_sharpness_lap is not None
    assert rep.post_sharpness_lap > rep.raw_sharpness_lap
    assert len(rep.operations) >= 2
    assert enh_bytes != b02_raw

    pf_a01 = prepare_file(
        REPO_ROOT / "documents" / "packet_alder" / "D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf",
        render_images=True,
    )
    rep_a01 = pf_a01.pages[0].preprocess_report
    assert rep_a01 is not None
    assert rep_a01.applied is False
    assert rep_a01.bypass_reason is not None and "digital" in rep_a01.bypass_reason.lower()

    pf_b02 = prepare_file(
        REPO_ROOT / "documents" / "packet_copper" / "E-02_Packing_List_scan.png",
        render_images=True,
    )
    assert pf_b02.pages[0].raw_image_bytes is not None
    assert pf_b02.pages[0].image_bytes != pf_b02.pages[0].raw_image_bytes


def test_inspect_intake_document_returns_seven_named_signal_matches(tmp_path: Path) -> None:
    """Intake inspection surfaces all 7 trade-signal checks with matched snippets."""
    pf_a01 = prepare_file(
        REPO_ROOT / "documents" / "packet_alder" / "D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf",
        render_images=False,
    )
    report = inspect_intake_document(pf_a01, ocr_fn=_macos_vision_ocr)
    assert report.is_valid is True
    assert report.readable_chars > 400
    assert len(report.signals) == 7
    assert report.signals_matched == 7
    matched_samples = [s.sample for s in report.signals if s.matched and s.sample]
    assert len(matched_samples) >= 6

    blank_img = tmp_path / "blank.png"
    im = Image.new("RGB", (400, 300), color=(230, 235, 240))
    ImageDraw.Draw(im).rectangle((50, 50, 350, 250), outline=(90, 110, 140))
    im.save(blank_img)
    rep_bad = inspect_intake_document(prepare_file(blank_img), ocr_fn=_macos_vision_ocr)
    assert rep_bad.is_valid is False
    assert rep_bad.signals_matched == 0


def test_ui_five_stage_payload_exposes_raw_preview_ledger_matrix_and_evidence_duels() -> None:
    """Unified 5-stage UI backend exposes raw vs enhanced previews, ledger, matrix, and duels."""
    _, raw_b02 = _get_preview_bytes("packet_copper", "E-02_Packing_List_scan.png", page=1, raw=True)
    _, enh_b02 = _get_preview_bytes("packet_copper", "E-02_Packing_List_scan.png", page=1, raw=False)
    assert raw_b02 != enh_b02

    ref = load_reference_data()
    res = execute_selection(
        {
            "tenant_id": "alder_vine",
            "apply_corrections": True,
            "engines": ["deterministic"],
            "selected_files": [
                {"shipment": "packet_alder", "file": f}
                for f in (
                    "D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf",
                    "D-02_Invoice_photo_KAV-INV-2027-0121.jpg",
                    "D-03_Packing_List_KAV-PL-2027-0117.xlsx",
                    "D-04_Bill_of_Lading_TRLV8841207_scan.pdf",
                    "D-05_Forwarder_scan_COO_and_CoA.pdf",
                )
            ],
        },
        ref,
    )
    assert set(res["timings_ms"].keys()) == {"step1", "step2", "step3", "step4", "step5"}
    assert len(res["step1_intake"][0]["validation_report"]["signals"]) == 7

    prep_by_file = {item["file"]: item for item in res["step2_preprocess"]}
    assert (
        prep_by_file["D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf"]["pages"][0]["report"][
            "applied"
        ]
        is False
    )
    # Photo intake needs OCR/vision; offline it is gated out of stage 2.
    assert "D-02_Invoice_photo_KAV-INV-2027-0121.jpg" not in prep_by_file

    run = res["engine_runs"]["deterministic"]
    ledger = run["normalisation_ledger"]
    assert len(ledger) >= 4
    kinds = {entry["category"] for entry in ledger}
    assert {"Piece Rule", "Standing SKU Rule"}.issubset(kinds)

    rec = run["reconciliation"]
    matrix = rec["alignment_matrix"]
    assert len(matrix["rows"]) >= 5
    duels = rec["evidence_duels"]
    crit_duels = [d for d in duels if d["severity"] == "CRITICAL"]
    assert len(crit_duels) >= 1
    assert any(
        len(d["resolved_sources"]) >= 2
        and any(s.get("bbox") or s.get("cell") for s in d["resolved_sources"])
        for d in crit_duels
    )
