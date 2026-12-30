"""Stage 02 Adaptive Scan Pre-Processing: deskew, LAB luminance CLAHE, and unsharp restoration."""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class PagePreprocessReport(BaseModel):
    """Structured before/after scan quality and geometry telemetry for one page."""

    model_config = ConfigDict(extra="forbid")

    page: int
    kind: str
    applied: bool
    bypass_reason: str | None = None
    raw_skew_deg: float | None = None
    post_skew_deg: float | None = None
    raw_contrast_std: float | None = None
    post_contrast_std: float | None = None
    raw_sharpness_lap: float | None = None
    post_sharpness_lap: float | None = None
    operations: list[str] = Field(default_factory=list)


def bypass_preprocess_report(page: int, kind: str, reason: str) -> PagePreprocessReport:
    """Create a structured bypass report for born-digital vector PDFs or Excel sheets."""
    return PagePreprocessReport(page=page, kind=kind, applied=False, bypass_reason=reason)


def estimate_skew_angle_deg(bgr_or_gray: np.ndarray) -> float:
    """Estimate document text-line skew angle in degrees (-15..+15) on a fast thumbnail."""
    gray = cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY) if bgr_or_gray.ndim == 3 else bgr_or_gray
    h, w = gray.shape[:2]
    max_edge = max(h, w)
    if max_edge > 960:
        scale = 960.0 / max_edge
        gray = cv2.resize(
            gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
        )

    inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (24, 3))
    connected = cv2.dilate(inv, kernel, iterations=1)
    lines = cv2.HoughLinesP(
        connected,
        1,
        np.pi / 1800,
        threshold=80,
        minLineLength=max(40, gray.shape[1] // 6),
        maxLineGap=16,
    )
    if lines is None:
        return 0.0

    angles = [
        float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        for x1, y1, x2, y2 in lines.reshape(-1, 4)
        if -15.0 <= np.degrees(np.arctan2(y2 - y1, x2 - x1)) <= 15.0
    ]
    return float(np.median(angles)) if len(angles) >= 5 else 0.0


def preprocess_page_image(
    raw_bytes: bytes,
    *,
    page: int = 1,
    kind: str = "image",
) -> tuple[bytes, PagePreprocessReport]:
    """Measure raw scan quality, apply needed deskew/CLAHE/unsharp, and measure post quality."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return raw_bytes, bypass_preprocess_report(page, kind, "Unreadable image buffer")

    raw_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    raw_skew = round(estimate_skew_angle_deg(raw_gray), 2)
    raw_contrast = round(float(raw_gray.std()), 1)
    raw_sharpness = round(float(cv2.Laplacian(raw_gray, cv2.CV_64F).var()), 1)

    ops: list[str] = []
    if abs(raw_skew) >= 0.25:
        h, w = bgr.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), raw_skew, 1.0)
        bgr = cv2.warpAffine(
            bgr,
            mat,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        ops.append(f"deskew {raw_skew:+.1f}°")

    mid_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float(mid_gray.std()) < 42.0:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        bgr = cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        ops.append("CLAHE contrast")

    mid_gray2 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float(cv2.Laplacian(mid_gray2, cv2.CV_64F).var()) < 800.0:
        blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=1.15)
        bgr = cv2.addWeighted(bgr, 1.45, blurred, -0.45, 0)
        ops.append("unsharp")

    if not ops:
        return (
            raw_bytes,
            PagePreprocessReport(
                page=page,
                kind=kind,
                applied=False,
                bypass_reason="Scan already straight, high-contrast, and sharp",
                raw_skew_deg=raw_skew,
                post_skew_deg=raw_skew,
                raw_contrast_std=raw_contrast,
                post_contrast_std=raw_contrast,
                raw_sharpness_lap=raw_sharpness,
                post_sharpness_lap=raw_sharpness,
                operations=[],
            ),
        )

    post_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    post_skew = round(estimate_skew_angle_deg(post_gray), 2)
    post_contrast = round(float(post_gray.std()), 1)
    post_sharpness = round(float(cv2.Laplacian(post_gray, cv2.CV_64F).var()), 1)

    ok, enc = cv2.imencode(".png", bgr)
    out_bytes = enc.tobytes() if ok else raw_bytes
    report = PagePreprocessReport(
        page=page,
        kind=kind,
        applied=ok,
        raw_skew_deg=raw_skew,
        post_skew_deg=post_skew,
        raw_contrast_std=raw_contrast,
        post_contrast_std=post_contrast,
        raw_sharpness_lap=raw_sharpness,
        post_sharpness_lap=post_sharpness,
        operations=ops,
    )
    return out_bytes, report


def enhance_document_image_with_info(raw_bytes: bytes) -> tuple[bytes, str | None]:
    """Backward-compatible wrapper returning (enhanced_bytes, summary_note)."""
    out, rep = preprocess_page_image(raw_bytes, page=1, kind="image")
    note = ", ".join(rep.operations) if rep.operations else None
    return out, note


def enhance_document_image(raw_bytes: bytes) -> bytes:
    """Return enhanced PNG bytes for tilted/low-contrast/soft scans."""
    return preprocess_page_image(raw_bytes, page=1, kind="image")[0]
