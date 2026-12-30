#!/usr/bin/env python3
"""Process one shipment directory for a tenant into out/<shipment_id>/."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from citebase.config import DEFAULT_STORE_DIR, ReferenceData, load_reference_data
from citebase.extractors import ExtractionBackend, RoutedVLMExtractor
from citebase.intake import list_shipment_files, prepare_file
from citebase.models import ExtractedDocument, ExtractionRunUsage, ShipmentRecord
from citebase.normalise import validate_tenant_id
from citebase.reconcile import reconcile_shipment


def process_shipment(
    *,
    tenant_id: str,
    shipment_dir: Path,
    out_dir: Path,
    reference_data: ReferenceData | None = None,
    extractor: ExtractionBackend | None = None,
    store_dir: Path | None = None,
    write_subdir: bool = True,
    include_grounding: bool = False,
) -> ShipmentRecord:
    """Run intake, extraction, tenant corrections, reconciliation, and optional grounding."""
    t0 = time.perf_counter()
    validate_tenant_id(tenant_id)
    ref = reference_data or load_reference_data()
    backend = extractor or RoutedVLMExtractor(ref.document_schema)

    files = list_shipment_files(shipment_dir)
    all_docs: list[ExtractedDocument] = []
    prepared_by_name = {}
    total_usage = ExtractionRunUsage()

    for fpath in files:
        docs, usage = backend.extract_file(fpath, tenant_id)
        all_docs.extend(docs)
        if include_grounding:
            prepared_by_name[fpath.name] = prepare_file(
                fpath, render_images=(fpath.suffix.lower() != ".xlsx")
            )
        total_usage.llm_calls += usage.llm_calls
        total_usage.input_tokens += usage.input_tokens
        total_usage.output_tokens += usage.output_tokens
        total_usage.estimated_cost_usd += usage.estimated_cost_usd

    applied_ids: list[str] = []
    corr_metrics = []
    skus_by_ref: dict[str, str] = {}

    if store_dir is not None and store_dir.exists():
        from citebase.corrections import TenantCorrectionStore

        store = TenantCorrectionStore(store_dir)
        all_docs, applied_ids, corr_metrics, skus_by_ref, _skipped = store.apply_for_tenant(
            tenant_id=tenant_id,
            docs=all_docs,
        )

    shipment_id = shipment_dir.name
    duration = time.perf_counter() - t0
    record = reconcile_shipment(
        shipment_id=shipment_id,
        tenant_id=tenant_id,
        extracted_docs=all_docs,
        reference_data=ref,
        applied_corrections=applied_ids,
        correction_metrics=corr_metrics,
        customer_skus_by_ref=skus_by_ref,
        duration_seconds=duration,
        usage=total_usage,
    )

    target_dir = (out_dir / shipment_id) if write_subdir else out_dir
    ext_out_dir = target_dir / "extractions"
    ext_out_dir.mkdir(parents=True, exist_ok=True)

    # Group docs per source file so multi-document PDFs write _doc1, _doc2 deterministically
    by_source: dict[str, list[ExtractedDocument]] = {}
    for d in all_docs:
        by_source.setdefault(d.extraction.file, []).append(d)

    for src_file, docs in by_source.items():
        stem = Path(src_file).stem
        for idx, d in enumerate(docs, start=1):
            suffix = f"_doc{idx}" if len(docs) > 1 else ""
            out_path = ext_out_dir / f"{stem}{suffix}.json"
            out_path.write_text(
                json.dumps(d.extraction.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            if include_grounding:
                from citebase.grounding import ground_document

                grd_dir = target_dir / "grounding"
                grd_dir.mkdir(parents=True, exist_ok=True)
                g = ground_document(d.extraction, prepared_by_name[src_file])
                (grd_dir / f"{stem}{suffix}.grounding.json").write_text(
                    json.dumps(g.model_dump(mode="json"), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    record_path = target_dir / "shipment_record.json"
    record_path.write_text(
        json.dumps(record.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Process all documents of a shipment for a tenant."
    )
    parser.add_argument("--tenant", required=True, help="Tenant identifier (e.g. alder_vine)")
    parser.add_argument("--shipment", type=Path, required=True, help="Path to shipment folder")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--store",
        type=Path,
        default=DEFAULT_STORE_DIR,
        help="Optional per-tenant corrections store directory",
    )
    parser.add_argument(
        "--engine",
        choices=["auto", "deterministic", "cloud", "mlx", "mlx-qwen35", "mlx-qwen25", "ocr"],
        default="auto",
        help="Backend: auto, cloud, mlx/mlx-qwen35 (Qwen3.5-9B), mlx-qwen25 (Qwen2.5-VL-7B), ocr",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass extraction cache and run live perception",
    )
    parser.add_argument(
        "--ground",
        action="store_true",
        help="Emit OCR bounding-box / Excel Sheet!Cell sidecars in grounding/*.grounding.json",
    )
    args = parser.parse_args()

    ref = load_reference_data()
    use_cache = not args.no_cache
    if args.engine == "deterministic":
        from citebase.deterministic import DeterministicExtractor

        extractor: ExtractionBackend = DeterministicExtractor()
    elif args.engine in {"mlx", "mlx-qwen35"}:
        from citebase.local_extractors import QWEN35_MLX_MODEL, MLXVLMExtractor

        extractor = MLXVLMExtractor(
            ref.document_schema, model_id=QWEN35_MLX_MODEL, use_cache=use_cache
        )
    elif args.engine == "mlx-qwen25":
        from citebase.local_extractors import QWEN25_MLX_MODEL, MLXVLMExtractor

        extractor = MLXVLMExtractor(
            ref.document_schema, model_id=QWEN25_MLX_MODEL, use_cache=use_cache
        )
    elif args.engine == "ocr":
        from citebase.local_extractors import VisionOCRExtractor

        extractor = VisionOCRExtractor(ref.document_schema, use_cache=use_cache)
    elif args.engine == "cloud":
        extractor = RoutedVLMExtractor(
            ref.document_schema, use_cache=use_cache, allow_local_fallback=False
        )
    else:
        extractor = RoutedVLMExtractor(
            ref.document_schema, use_cache=use_cache, allow_local_fallback=True
        )
    record = process_shipment(
        tenant_id=args.tenant,
        shipment_dir=args.shipment,
        out_dir=args.out,
        reference_data=ref,
        extractor=extractor,
        store_dir=args.store,
        include_grounding=args.ground,
    )
    by_sev = {"CRITICAL": 0, "WARNING": 0, "INFO": 0}
    for m in record.cross_check_metrics:
        by_sev[m.severity] += 1
    rec_file = args.out / record.shipment_id / "shipment_record.json"
    print(
        f"[{record.tenant_id}] {record.shipment_id} -> {rec_file} | "
        f"docs={len(record.shipment_summary.documents)} | "
        f"USD=${record.shipment_summary.total_amount_usd or 0:,.2f} | "
        f"CRITICAL={by_sev['CRITICAL']} WARNING={by_sev['WARNING']} INFO={by_sev['INFO']}"
    )


if __name__ == "__main__":
    main()
