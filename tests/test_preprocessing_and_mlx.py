"""Tests for adaptive scan deskew/enhancement and MLX mixed-separator weight accuracy."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from citebase.config import REPO_ROOT, load_reference_data
from citebase.intake import estimate_skew_angle_deg, prepare_file
from citebase.local_extractors import (
    QWEN25_MLX_MODEL,
    QWEN35_MLX_MODEL,
    MLXVLMExtractor,
    _extract_json_payload,
)
from citebase.normalise import parse_local_number
from evaluate import compare_document
from ui import execute_selection


def _img_metrics(img_bytes: bytes) -> tuple[float, float, float]:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    skew = estimate_skew_angle_deg(bgr)
    contrast = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return skew, contrast, sharpness


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("10,600.000", 10600.0),
        ("11,500.000", 11500.0),
        ("11.000,000", 11000.0),
        ("7.000.000", 7000.0),
        ("7.630.000", 7630.0),
        ("1.234.567", 1234567.0),
    ],
)
def test_parse_local_number_mixed_separators_and_three_decimal_weights(
    raw: str, expected: float
) -> None:
    assert parse_local_number(raw) == pytest.approx(expected)


def test_intake_deskews_and_upgrades_b02_and_a02_scans() -> None:
    """Skewed/faded scans (E-02, D-02) are deskewed and sharpened during prepare_file."""
    b02_path = REPO_ROOT / "documents" / "packet_copper" / "E-02_Packing_List_scan.png"
    raw_skew, raw_contrast, raw_sharp = _img_metrics(b02_path.read_bytes())
    assert abs(raw_skew) > 0.8

    pf_b02 = prepare_file(b02_path, render_images=True)
    assert pf_b02.pages[0].image_bytes is not None
    post_skew, post_contrast, post_sharp = _img_metrics(pf_b02.pages[0].image_bytes)
    assert abs(post_skew) < 0.35
    assert post_contrast > raw_contrast
    assert post_sharp > raw_sharp

    a02_path = REPO_ROOT / "documents" / "packet_alder" / "D-02_Invoice_photo_KAV-INV-2027-0121.jpg"
    raw_a02_skew, _, raw_a02_sharp = _img_metrics(a02_path.read_bytes())
    assert abs(raw_a02_skew) > 2.5

    pf_a02 = prepare_file(a02_path, render_images=True)
    assert pf_a02.pages[0].image_bytes is not None
    post_a02_skew, _, post_a02_sharp = _img_metrics(pf_a02.pages[0].image_bytes)
    assert abs(post_a02_skew) < 0.6
    assert post_a02_sharp > raw_a02_sharp


def test_deterministic_e01_matches_golden() -> None:
    """Offline engine extracts the digital invoice exactly and matches golden."""
    from citebase.deterministic import DeterministicExtractor

    ref = load_reference_data()
    docs, _ = DeterministicExtractor().extract_file(
        REPO_ROOT / "documents" / "packet_copper" / "E-01_Commercial_Invoice_KAV-INV-2027-0130.pdf",
        "copperline",
    )
    assert len(docs) == 1
    ext = docs[0].extraction
    assert ext.net_weight == 10600.0
    assert ext.gross_weight == 11500.0
    assert ext.total_packages == 1700
    assert [g.reference for g in ext.goods] == ["KV-OL-2L", "KV-DT-500"]
    golden = json.loads((REPO_ROOT / "golden" / "E-01.json").read_text(encoding="utf-8"))
    recs, _errs = compare_document(golden, ext.model_dump(mode="json"), ref.rates_to_usd)
    assert sum(1 for _, r_ok, _, _, _ in recs if r_ok) / len(recs) == 1.0


def test_extract_json_payload_strips_qwen35_think_blocks_with_braces() -> None:
    """Qwen3.5 <think> blocks containing braces must be stripped before JSON slicing."""
    raw = (
        "<think>\nChecking row dict {pkg: 1200} before answering.\n</think>\n\n"
        '{"documents": [{"extraction": {"document_type": "commercial_invoice"}}]}'
    )
    docs = _extract_json_payload(raw)
    assert len(docs) == 1
    assert docs[0]["extraction"]["document_type"] == "commercial_invoice"


def test_mlx_engine_tags_isolated_and_deterministic_ui_run() -> None:
    """MLX model variants keep distinct cache tags; deterministic UI run works offline."""
    ref = load_reference_data()
    ext_25 = MLXVLMExtractor(ref.document_schema, model_id=QWEN25_MLX_MODEL)
    ext_35 = MLXVLMExtractor(ref.document_schema, model_id=QWEN35_MLX_MODEL)
    assert ext_25.cache.engine_tag != ext_35.cache.engine_tag

    res = execute_selection(
        {
            "tenant_id": "copperline",
            "apply_corrections": False,
            "engines": ["deterministic"],
            "selected_files": [
                {"shipment": "packet_copper",
                 "file": "E-01_Commercial_Invoice_KAV-INV-2027-0130.pdf"},
                {"shipment": "packet_copper", "file": "E-02_Packing_List_scan.png"},
            ],
        },
        ref,
    )
    assert res["engines"] == ["deterministic"]
    assert res["engine_runs"]["deterministic"]["comparisons"]
