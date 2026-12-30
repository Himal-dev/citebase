#!/usr/bin/env python3
"""Replay reference/corrections_scenario.json step-by-step with strict tenant isolation."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from citebase.config import ReferenceData, load_reference_data
from citebase.corrections import CorrectionRecord, TenantCorrectionStore
from citebase.extractors import ExtractionBackend, RoutedVLMExtractor
from citebase.intake import list_shipment_files
from citebase.models import CitebaseError, ExtractedDocument, ExtractionRunUsage
from citebase.reconcile import reconcile_shipment


def run_scenario(
    scenario_path: Path,
    out_dir: Path,
    *,
    reference_data: ReferenceData | None = None,
    extractor: ExtractionBackend | None = None,
) -> dict[str, Any]:
    """Execute all scenario steps sequentially in a clean, tenant-partitioned store."""
    raw_scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
    corrections_by_id = {
        item["id"]: CorrectionRecord.model_validate(item)
        for item in raw_scenario.get("corrections", [])
    }
    steps = raw_scenario.get("steps", [])

    ref = reference_data or load_reference_data()
    if extractor is not None:
        backend = extractor
    elif __import__("os").environ.get("CITEBASE_ENGINE") == "deterministic":
        from citebase.deterministic import DeterministicExtractor

        backend = DeterministicExtractor()
    else:
        backend = RoutedVLMExtractor(ref.document_schema)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    store = TenantCorrectionStore(out_dir / "tenant_store")

    step_reports: list[dict[str, Any]] = []

    print("=== Citebase Corrections Scenario Replay ===")
    for step_obj in steps:
        step_num = int(step_obj["step"])
        action = step_obj["action"]

        if action == "submit_corrections":
            ids = step_obj["ids"]
            records = []
            for cid in ids:
                if cid not in corrections_by_id:
                    raise CitebaseError(f"Unknown correction id {cid!r} in step {step_num}")
                records.append(corrections_by_id[cid])
            audits = store.submit(records)
            step_info = {
                "step": step_num,
                "action": action,
                "submitted_ids": ids,
                "decisions": [a.model_dump(mode="json") for a in audits],
            }
            step_reports.append(step_info)
            print(f"\n[Step {step_num}] submit_corrections: {ids}")
            for a in audits:
                print(f"  - {a.correction_id} (tenant={a.tenant_id}): {a.decision} -> {a.reason}")
            continue

        if action == "process":
            t0 = time.perf_counter()
            tenant_id = step_obj["tenant_id"]
            ship_dir = Path(step_obj["shipment"])
            files = list_shipment_files(ship_dir)

            raw_docs: list[ExtractedDocument] = []
            total_usage = ExtractionRunUsage()
            for fpath in files:
                docs, u = backend.extract_file(fpath, tenant_id)
                raw_docs.extend(docs)
                total_usage.llm_calls += u.llm_calls
                total_usage.input_tokens += u.input_tokens
                total_usage.output_tokens += u.output_tokens
                total_usage.estimated_cost_usd += u.estimated_cost_usd

            patched_docs, applied_ids, corr_metrics, skus_by_ref, audit_log = (
                store.apply_for_tenant(tenant_id=tenant_id, docs=raw_docs)
            )
            duration = time.perf_counter() - t0
            record = reconcile_shipment(
                shipment_id=ship_dir.name,
                tenant_id=tenant_id,
                extracted_docs=patched_docs,
                reference_data=ref,
                applied_corrections=applied_ids,
                correction_metrics=corr_metrics,
                customer_skus_by_ref=skus_by_ref,
                duration_seconds=duration,
                usage=total_usage,
            )

            step_folder = out_dir / f"step_{step_num:02d}_{tenant_id}_{ship_dir.name}"
            step_folder.mkdir(parents=True, exist_ok=True)
            rec_path = step_folder / "shipment_record.json"
            rec_path.write_text(
                json.dumps(record.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            skipped = [a for a in audit_log if not a.applied]
            skus_snapshot = {g.reference: g.customer_sku for g in record.shipment_summary.goods}
            by_sev = {"CRITICAL": 0, "WARNING": 0, "INFO": 0}
            for m in record.cross_check_metrics:
                by_sev[m.severity] += 1

            step_info = {
                "step": step_num,
                "action": action,
                "tenant_id": tenant_id,
                "shipment_id": ship_dir.name,
                "shipment_record_path": str(rec_path),
                "applied_corrections": applied_ids,
                "skipped_corrections": [s.model_dump(mode="json") for s in skipped],
                "customer_skus": skus_snapshot,
                "severity_counts": by_sev,
            }
            step_reports.append(step_info)

            print(
                f"\n[Step {step_num}] process tenant={tenant_id} "
                f"shipment={ship_dir.name} -> {rec_path}"
            )
            print(f"  applied_corrections: {applied_ids}")
            print(f"  goods customer_skus: {skus_snapshot}")
            print(
                f"  findings: CRITICAL={by_sev['CRITICAL']}, "
                f"WARNING={by_sev['WARNING']}, INFO={by_sev['INFO']}"
            )
            for s in skipped:
                print(f"  skipped {s.correction_id}: [{s.decision}] {s.reason}")
            continue

        raise CitebaseError(f"Unsupported scenario action {action!r} at step {step_num}")

    summary_payload = {
        "scenario_file": str(scenario_path),
        "steps": step_reports,
    }
    (out_dir / "replay_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run step-by-step corrections scenario.")
    parser.add_argument("scenario", type=Path, help="Path to corrections_scenario.json")
    parser.add_argument("--out", type=Path, required=True, help="Scenario output directory")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass extraction cache and call live LLM provider",
    )
    parser.add_argument(
        "--engine", choices=["auto", "deterministic"], default="auto",
        help="deterministic runs offline on digital documents",
    )
    args = parser.parse_args()

    ref = load_reference_data()
    if args.engine == "deterministic":
        from citebase.deterministic import DeterministicExtractor

        extractor = DeterministicExtractor()  # type: ignore
    else:
        extractor = RoutedVLMExtractor(ref.document_schema, use_cache=not args.no_cache)
    run_scenario(args.scenario, args.out, reference_data=ref, extractor=extractor)


if __name__ == "__main__":
    main()
