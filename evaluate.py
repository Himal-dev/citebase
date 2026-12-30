#!/usr/bin/env python3
"""Evaluate predicted extractions and shipment records against golden/."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import jsonschema

from citebase.config import DEFAULT_ACCURACY_THRESHOLD, load_reference_data
from citebase.normalise import amounts_equal, entities_equal, text_equivalent, to_kg, weights_equal


def _discover_predictions(
    pred_dir: Path,
) -> tuple[list[tuple[Path, dict[str, Any]]], list[tuple[Path, dict[str, Any]]]]:
    """Find top-level predicted DocumentExtraction and ShipmentRecord JSON files."""
    extractions: list[tuple[Path, dict[str, Any]]] = []
    shipments: list[tuple[Path, dict[str, Any]]] = []
    # Skip scenario replay subdirectory when evaluating top-level out/ to avoid counting 4x steps
    for path in sorted(pred_dir.rglob("*.json")):
        rel_parts = path.relative_to(pred_dir).parts
        if "scenario" in rel_parts and pred_dir.name != "scenario":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        if {"file", "pages", "document_type", "goods"}.issubset(data.keys()):
            extractions.append((path, data))
        elif {"shipment_id", "tenant_id", "shipment_summary", "cross_check_metrics"}.issubset(
            data.keys()
        ):
            shipments.append((path, data))
    return extractions, shipments


def _fields_match_business_rules(
    field_path: str,
    golden_val: Any,
    pred_val: Any,
    *,
    doc_currency: str | None,
    doc_weight_unit: str | None,
    rates_to_usd: dict[str, Any],
) -> bool:
    """Compare a single leaf field using reference/business_rules.md equivalences."""
    if golden_val == pred_val:
        return True
    if golden_val is None or pred_val is None:
        return False

    if field_path.endswith(".name") and isinstance(golden_val, str) and isinstance(pred_val, str):
        return entities_equal(golden_val, pred_val)

    if any(
        field_path.endswith(suffix)
        for suffix in (".address", "port_of_loading", "port_of_discharge", ".description")
    ):
        return text_equivalent(str(golden_val), str(pred_val))

    if field_path.endswith(("net_weight", "gross_weight")):
        g_kg = to_kg(float(golden_val), doc_weight_unit)
        p_kg = to_kg(float(pred_val), doc_weight_unit)
        return g_kg is not None and p_kg is not None and weights_equal(g_kg, p_kg)

    if field_path.endswith(("total_amount", "unit_price", "total_price")):
        ccy = doc_currency or "USD"
        return amounts_equal(float(golden_val), ccy, float(pred_val), ccy, rates_to_usd)

    if isinstance(golden_val, (int, float)) and isinstance(pred_val, (int, float)):
        return abs(float(golden_val) - float(pred_val)) <= 1e-6

    if isinstance(golden_val, list) and isinstance(pred_val, list):
        return [str(x).strip() for x in golden_val] == [str(x).strip() for x in pred_val]

    return False


def compare_document(
    golden: dict[str, Any],
    pred: dict[str, Any],
    rates_to_usd: dict[str, Any],
) -> tuple[list[tuple[str, bool, bool, Any, Any]], list[str]]:
    """Return list of (field_group, rule_match, strict_match, golden_val, pred_val) + errors."""
    records: list[tuple[str, bool, bool, Any, Any]] = []
    errors: list[str] = []
    ccy = golden.get("currency") or pred.get("currency")
    w_unit = golden.get("weight_unit") or pred.get("weight_unit")

    for key, g_val in golden.items():
        p_val = pred.get(key)
        if key == "goods":
            g_goods = g_val or []
            p_goods = p_val or []
            max_len = max(len(g_goods), len(p_goods))
            for idx in range(max_len):
                if idx >= len(g_goods) or idx >= len(p_goods):
                    records.append(("goods.line_count", False, False, len(g_goods), len(p_goods)))
                    errors.append(
                        f"goods[{idx}]: line count golden={len(g_goods)} != pred={len(p_goods)}"
                    )
                    continue
                g_item, p_item = g_goods[idx], p_goods[idx]
                item_w_unit = g_item.get("weight_unit") or w_unit
                for gk, gvv in g_item.items():
                    pvv = p_item.get(gk)
                    fpath = f"goods.{gk}"
                    strict_ok = gvv == pvv
                    rule_ok = _fields_match_business_rules(
                        fpath,
                        gvv,
                        pvv,
                        doc_currency=ccy,
                        doc_weight_unit=item_w_unit,
                        rates_to_usd=rates_to_usd,
                    )
                    records.append((fpath, rule_ok, strict_ok, gvv, pvv))
                    if not rule_ok:
                        errors.append(f"goods[{idx}].{gk}: golden={gvv!r} != pred={pvv!r}")
        elif isinstance(g_val, dict):
            p_dict = p_val if isinstance(p_val, dict) else {}
            for sk, sv in g_val.items():
                psv = p_dict.get(sk)
                fpath = f"{key}.{sk}"
                strict_ok = sv == psv
                rule_ok = _fields_match_business_rules(
                    fpath,
                    sv,
                    psv,
                    doc_currency=ccy,
                    doc_weight_unit=w_unit,
                    rates_to_usd=rates_to_usd,
                )
                records.append((fpath, rule_ok, strict_ok, sv, psv))
                if not rule_ok:
                    errors.append(f"{fpath}: golden={sv!r} != pred={psv!r}")
        else:
            strict_ok = g_val == p_val
            rule_ok = _fields_match_business_rules(
                key,
                g_val,
                p_val,
                doc_currency=ccy,
                doc_weight_unit=w_unit,
                rates_to_usd=rates_to_usd,
            )
            records.append((key, rule_ok, strict_ok, g_val, p_val))
            if not rule_ok:
                errors.append(f"{key}: golden={g_val!r} != pred={p_val!r}")
    return records, errors


def evaluate(pred_dir: Path, golden_dir: Path, threshold: float) -> int:
    """Run quality checks and return process exit code (0=pass, 1=fail)."""
    ref = load_reference_data()
    pred_extractions, pred_shipments = _discover_predictions(pred_dir)
    if not pred_extractions:
        print(
            f"ERROR: No predicted DocumentExtraction JSON files found under {pred_dir}",
            file=sys.stderr,
        )
        return 1

    schema_failures: list[str] = []
    pred_by_file_pages: dict[tuple[str, tuple[int, ...]], dict[str, Any]] = {}
    pred_by_file_type: dict[tuple[str, str], dict[str, Any]] = {}

    for path, doc in pred_extractions:
        try:
            jsonschema.validate(instance=doc, schema=ref.document_schema)
        except jsonschema.ValidationError as exc:
            schema_failures.append(f"{path}: {exc.message}")
        key_fp = (doc["file"], tuple(doc.get("pages") or []))
        pred_by_file_pages[key_fp] = doc
        pred_by_file_type[(doc["file"], doc["document_type"])] = doc

    for path, ship in pred_shipments:
        try:
            jsonschema.validate(instance=ship, schema=ref.shipment_schema)
        except jsonschema.ValidationError as exc:
            schema_failures.append(f"{path}: {exc.message}")

    golden_files = sorted(golden_dir.glob("*.json"))
    if not golden_files:
        print(f"ERROR: No golden JSON files found in {golden_dir}", file=sys.stderr)
        return 1

    per_field_stats: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    doc_summaries: list[str] = []
    all_mismatches: list[str] = []
    missing_docs = 0

    for gf in golden_files:
        g = json.loads(gf.read_text(encoding="utf-8"))
        key_fp = (g["file"], tuple(g.get("pages") or []))
        pred = pred_by_file_pages.get(key_fp) or pred_by_file_type.get(
            (g["file"], g["document_type"])
        )
        if pred is None:
            missing_docs += 1
            all_mismatches.append(
                f"[{gf.name}] MISSING prediction for {g['file']} pages={g.get('pages')}"
            )
            continue
        recs, errs = compare_document(g, pred, ref.rates_to_usd)
        rule_hits = sum(1 for _, r_ok, _, _, _ in recs if r_ok)
        strict_hits = sum(1 for _, _, s_ok, _, _ in recs if s_ok)
        doc_summaries.append(
            f"  {gf.name:<12} ({g['file']}) -> "
            f"rule_acc={rule_hits}/{len(recs)} ({rule_hits / len(recs) * 100:.1f}%), "
            f"strict_acc={strict_hits}/{len(recs)} ({strict_hits / len(recs) * 100:.1f}%)"
        )
        for fname, r_ok, s_ok, _, _ in recs:
            per_field_stats[fname].append((r_ok, s_ok))
        for e in errs:
            all_mismatches.append(f"  [{gf.name}] {e}")

    total_fields = sum(len(v) for v in per_field_stats.values())
    total_rule_ok = sum(sum(1 for r_ok, _ in v if r_ok) for v in per_field_stats.values())
    total_strict_ok = sum(sum(1 for _, s_ok in v if s_ok) for v in per_field_stats.values())
    overall_acc = (total_rule_ok / total_fields) if total_fields and missing_docs == 0 else 0.0
    strict_acc = (total_strict_ok / total_fields) if total_fields and missing_docs == 0 else 0.0

    print("=== Citebase Quality Evaluation ===")
    print(
        f"Predicted extractions validated: {len(pred_extractions)} | "
        f"Shipment records: {len(pred_shipments)}"
    )
    print(f"Schema validation errors:        {len(schema_failures)}")
    print("\n--- Per-Document Accuracy (vs golden/) ---")
    for line in doc_summaries:
        print(line)

    print("\n--- Per-Field Accuracy ---")
    print(f"  {'Field':<30} {'Rule Acc':>12} {'Strict Acc':>12}")
    for fname in sorted(per_field_stats):
        vals = per_field_stats[fname]
        r_cnt = sum(1 for r_ok, _ in vals if r_ok)
        s_cnt = sum(1 for _, s_ok in vals if s_ok)
        r_pct = r_cnt / len(vals) * 100
        s_pct = s_cnt / len(vals) * 100
        print(
            f"  {fname:<30} {r_cnt:>3}/{len(vals):<3} ({r_pct:5.1f}%) "
            f"{s_cnt:>3}/{len(vals):<3} ({s_pct:5.1f}%)"
        )

    if all_mismatches:
        print("\n--- Field Discrepancies vs Reference ---")
        for m in all_mismatches:
            print(m)

    if schema_failures:
        print("\n--- JSON Schema Failures ---")
        for sf in schema_failures:
            print(f"  {sf}")

    if pred_shipments:
        print("\n--- Shipment Cross-Check Findings, Time & Cost ---")
        for _path, ship in pred_shipments:
            metrics = ship.get("cross_check_metrics", [])
            by_sev: dict[str, int] = defaultdict(int)
            for m in metrics:
                by_sev[m["severity"]] += 1
            stats = ship.get("run_stats", {})
            print(
                f"  {ship['shipment_id']:<14} (tenant={ship['tenant_id']}) | "
                f"findings={len(metrics)} (CRITICAL={by_sev['CRITICAL']}, "
                f"WARNING={by_sev['WARNING']}, INFO={by_sev['INFO']}) | "
                f"time={stats.get('duration_seconds', 0.0):.2f}s | "
                f"llm_calls={stats.get('llm_calls', 0)} | "
                f"est_cost=${stats.get('estimated_cost_usd', 0.0):.4f}"
            )

    print(
        f"\nOVERALL ACCURACY: {total_rule_ok}/{total_fields} = {overall_acc * 100:.2f}% "
        f"(strict literal: {strict_acc * 100:.2f}%, threshold: {threshold * 100:.1f}%)"
    )

    passed = missing_docs == 0 and not schema_failures and overall_acc >= threshold
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predictions against golden answers.")
    parser.add_argument(
        "--pred", type=Path, required=True, help="Directory containing predicted JSONs"
    )
    parser.add_argument(
        "--golden", type=Path, required=True, help="Directory containing golden JSONs"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_ACCURACY_THRESHOLD,
        help=f"Minimum accuracy (0..1) required to pass (default: {DEFAULT_ACCURACY_THRESHOLD})",
    )
    args = parser.parse_args()
    sys.exit(evaluate(args.pred, args.golden, args.threshold))


if __name__ == "__main__":
    main()
