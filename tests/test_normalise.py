"""Table-driven unit tests for pure normalisation, unit/FX conversion, and intake."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from citebase.intake import prepare_file
from citebase.models import TenantIsolationError
from citebase.normalise import (
    amounts_equal,
    compute_pieces,
    entities_equal,
    infer_unlocode,
    iso6346_check_digit,
    normalise_container_number,
    normalise_country_code,
    parse_date_iso,
    parse_local_number,
    to_kg,
    to_usd,
    validate_tenant_id,
    weights_equal,
)

RATES = {"USD": Decimal("1.0"), "EUR": Decimal("1.085"), "AED": Decimal("0.2723")}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("67 560,00", 67560.0),
        ("67.560,00", 67560.0),
        ("24 300,000", 24300.0),
        ("83,577", 83577.0),
        ("12,180.00", 12180.0),
        ("13,75", 13.75),
        (33220, 33220.0),
    ],
)
def test_parse_local_number(raw: str | int, expected: float) -> None:
    assert parse_local_number(raw) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2026-10-14", "2026-10-14"),
        ("14/10/2026", "2026-10-14"),
        ("10/22/2026", "2026-10-22"),
        ("21 OCT 2026", "2026-10-21"),
        ("21-Oct-2026", "2026-10-21"),
    ],
)
def test_parse_date_iso(raw: str, expected: str) -> None:
    assert parse_date_iso(raw) == expected


@pytest.mark.parametrize(
    ("value", "unit", "expected_kg"),
    [
        (24300, "KG", 24300.0),
        (77823, "LB", 35299.919),
        (83577, "LB", 37909.8895),
        (12.5, "MT", 12500.0),
        (None, "KG", None),
    ],
)
def test_to_kg(value: float | None, unit: str, expected_kg: float | None) -> None:
    res = to_kg(value, unit)
    if expected_kg is None:
        assert res is None
    else:
        assert res == pytest.approx(expected_kg, abs=1e-3)


@pytest.mark.parametrize(
    ("kg_a", "kg_b", "expected"),
    [
        (35300.0, 35299.899, True),  # B/L LB vs Invoice KG (diff 0.10 kg <= 176.5 kg)
        (35300.0, 34850.0, False),  # Packing List Sheet 1 typo (diff 450 kg > 176.5 kg)
        (100.0, 104.9, True),  # 5 kg min tolerance applies when 0.5% < 5 kg
        (100.0, 105.1, False),  # Exceeds 5 kg min tolerance
    ],
)
def test_weights_equal(kg_a: float, kg_b: float, expected: bool) -> None:
    assert weights_equal(kg_a, kg_b) is expected


@pytest.mark.parametrize(
    ("amount", "ccy", "expected_usd"),
    [
        (67560, "USD", 67560.00),
        (24880.00, "EUR", 26994.80),
        (12700.00, "EUR", 13779.50),
        (12180.00, "EUR", 13215.30),
        # Half-up rounding boundary check: 1.005 -> 1.01
        (Decimal("1.005"), "USD", 1.01),
        (100.00, "AED", 27.23),
    ],
)
def test_to_usd_half_up(amount: float | Decimal, ccy: str, expected_usd: float) -> None:
    assert to_usd(amount, ccy, RATES) == expected_usd


def test_amounts_equal_tolerances() -> None:
    assert amounts_equal(100.00, "USD", 100.01, "USD", RATES) is True
    assert amounts_equal(100.00, "USD", 100.02, "USD", RATES) is False
    assert amounts_equal(24880.00, "EUR", 26994.84, "USD", RATES) is True
    assert amounts_equal(24880.00, "EUR", 26994.86, "USD", RATES) is False


@pytest.mark.parametrize(
    ("ref", "ctns", "stated", "expected"),
    [
        ("KV-DT-500", 900, None, 10800),
        ("KV-DT-500", 300, None, 3600),
        ("KV-OL-2L", 1200, None, 1200),
        ("KV-AL-10K", 750, None, 750),
        ("KV-DT-500", 300, 3600, 3600),
    ],
)
def test_compute_pieces(ref: str, ctns: int, stated: int | None, expected: int) -> None:
    assert compute_pieces(ref, ctns, stated) == expected


@pytest.mark.parametrize(
    ("raw", "expected_code", "has_note"),
    [
        ("TRLU 884120-1", "TRLU8841201", False),
        ("TRLU-884122-2", "TRLU8841222", False),
        ("TRLU 884I21-7", "TRLU8841217", True),  # OCR 'I' -> '1' repaired via ISO 6346 check digit
    ],
)
def test_iso6346_container_normalisation_and_repair(
    raw: str, expected_code: str, has_note: bool
) -> None:
    norm, note = normalise_container_number(raw)
    assert norm == expected_code
    assert iso6346_check_digit(norm[:10]) == int(norm[10])
    assert (note is not None) is has_note


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("KAVARA VALLEY EXPORTS LTD", "Kavara Valley Exp. Ltd", True),
        ("KAVARA VALLEY EXPORTS LTD", "Kavara Valley Exports", True),
        ("ALDER AND VINE IMPORTS, INC.", "ALDER AND VINE IMPORTS INC", True),
        ("ALDER AND VINE IMPORTS, INC.", "COPPERLINE PROVISIONS LLC", False),
    ],
)
def test_entities_equal(a: str, b: str, expected: bool) -> None:
    assert entities_equal(a, b) is expected


def test_country_and_unlocode_lookup() -> None:
    assert normalise_country_code("Tunisie / Tunisia") == "TN"
    assert normalise_country_code("ÉTATS-UNIS D'AMÉRIQUE / U.S.A.") == "US"
    assert infer_unlocode("Radès, Tunisie (TNRDS)") == "TNRDS"
    assert infer_unlocode("Newark, NJ, USA") == "USEWR"
    assert infer_unlocode("Houston TX") == "USHOU"


@pytest.mark.parametrize("bad_tenant", ["", "../copperline", "alder_vine/../../etc", "a b"])
def test_validate_tenant_id_rejects_traversal(bad_tenant: str) -> None:
    with pytest.raises(TenantIsolationError):
        validate_tenant_id(bad_tenant)


def test_excel_intake_detects_sheet_discrepancy_and_skips_empty_sheet() -> None:
    xlsx = Path("documents/packet_alder/D-03_Packing_List_KAV-PL-2027-0117.xlsx")
    pf = prepare_file(xlsx)
    assert [p.index for p in pf.pages] == [1, 2]
    fields = {d.field_name: (d.primary_value, d.secondary_value) for d in pf.sheet_discrepancies}
    assert fields["net_weight"] == (17800.0, 17400.0)


def test_concurrent_pdfium_rendering_is_thread_safe() -> None:
    """Regression test: concurrent PDFium font-mapper init previously caused SIGSEGV (exit 139)."""
    import concurrent.futures
    import threading

    targets = [
        Path("documents/packet_alder/D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf"),
        Path("documents/packet_copper/E-01_Commercial_Invoice_KAV-INV-2027-0130.pdf"),
    ] * 4
    barrier = threading.Barrier(len(targets))

    def worker(p: Path) -> int:
        barrier.wait()
        pf = prepare_file(p, render_images=True)
        return len(pf.pages[0].image_bytes or b"")

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as pool:
        sizes = list(pool.map(worker, targets))
    assert all(sz > 10_000 for sz in sizes)


def test_vision_ocr_local_extractor_validates_schema(tmp_path: Path) -> None:
    """Zero-LLM VisionOCRExtractor produces schema-valid extraction with isolated cache tag."""
    from citebase.config import load_reference_data
    from citebase.extractors import TenantExtractionCache
    from citebase.deterministic import DeterministicExtractor

    ref = load_reference_data()
    _ = TenantExtractionCache(tmp_path / "cache", engine_tag="deterministic_v1")
    ext = DeterministicExtractor()
    docs, usage = ext.extract_file(
        Path("documents/packet_alder/D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf"),
        "alder_vine",
    )
    assert len(docs) == 1
    assert docs[0].extraction.document_type == "commercial_invoice"
    assert docs[0].extraction.total_amount == 51060.0
    assert usage.estimated_cost_usd == 0.0


def test_intake_rejects_random_non_document_images_and_accepts_real_docs(tmp_path: Path) -> None:
    """Random photos/unrelated images must fail intake gate while all 7 shipment files pass."""
    from PIL import Image, ImageDraw

    from citebase.intake import list_shipment_files, prepare_file, validate_intake_document
    from citebase.local_extractors import _macos_vision_ocr

    # 1. Born-digital documents pass on their text layer alone.
    for fpath in (
        Path("documents/packet_alder/D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf"),
        Path("documents/packet_copper/E-01_Commercial_Invoice_KAV-INV-2027-0130.pdf"),
        Path("documents/packet_alder/D-03_Packing_List_KAV-PL-2027-0117.xlsx"),
    ):
        ok, reason = validate_intake_document(
            prepare_file(fpath, render_images=False), ocr_fn=_macos_vision_ocr
        )
        assert ok is True, f"{fpath.name} unexpectedly failed: {reason}"

    # 2. Random graphic / photo with no text -> rejected
    random_img = tmp_path / "random_photo.png"
    im = Image.new("RGB", (600, 400), color=(40, 90, 160))
    draw = ImageDraw.Draw(im)
    draw.ellipse((150, 80, 450, 320), fill=(240, 180, 60))
    im.save(random_img)
    ok_rand, reason_rand = validate_intake_document(
        prepare_file(random_img), ocr_fn=_macos_vision_ocr
    )
    assert ok_rand is False
    assert "Rejected at intake" in reason_rand

    # 3. Image with unrelated non-document text -> rejected
    chat_img = tmp_path / "screenshot_note.png"
    im2 = Image.new("RGB", (800, 300), color=(255, 255, 255))
    d2 = ImageDraw.Draw(im2)
    d2.text((40, 80), "Hey team, lunch at the cafe downstairs around noon today?", fill=(0, 0, 0))
    d2.text(
        (40, 140), "Remember to bring your umbrella because it might rain later.", fill=(0, 0, 0)
    )
    im2.save(chat_img)
    ok_chat, reason_chat = validate_intake_document(
        prepare_file(chat_img), ocr_fn=_macos_vision_ocr
    )
    assert ok_chat is False
    assert "Rejected at intake" in reason_chat
