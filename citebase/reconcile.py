"""Deterministic normalisation, scope-aware reconciliation, and ShipmentRecord assembly."""

from __future__ import annotations

from collections import OrderedDict
from decimal import Decimal
from typing import Any

import jsonschema

from citebase.config import LOW_CONFIDENCE_THRESHOLD, ReferenceData
from citebase.models import (
    ContainerSummary,
    CrossCheckMetric,
    DocumentRef,
    ExtractedDocument,
    ExtractionRunUsage,
    InvoiceSummary,
    MetricSource,
    Party,
    PortsAndDestination,
    RunStats,
    SchemaValidationError,
    ShipmentGoodSummary,
    ShipmentRecord,
    ShipmentSummary,
)
from citebase.normalise import (
    amounts_equal,
    compute_pieces,
    entities_equal,
    is_customs_broker_entity,
    to_kg,
    to_usd,
    validate_tenant_id,
    weights_equal,
)


def _src(doc: ExtractedDocument, value: Any) -> MetricSource:
    ext = doc.extraction
    page = ext.pages[0] if ext.pages else None
    return MetricSource(file=ext.file, page=page, document_type=ext.document_type, value=value)


def _pick_first_str(docs: list[ExtractedDocument], attr: str) -> str | None:
    for d in docs:
        val = getattr(d.extraction, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _pick_valid_carrier(
    bls: list[ExtractedDocument],
    fallback_docs: list[ExtractedDocument],
) -> str | None:
    """Prefer Bill of Lading carrier_name, ignoring notify-party customs brokers."""
    for group in (bls, fallback_docs):
        for d in group:
            val = d.extraction.carrier_name
            if isinstance(val, str) and val.strip() and not is_customs_broker_entity(val):
                return val.strip()
    return None


def _pick_party(docs: list[ExtractedDocument], attr: str) -> Party | None:
    for d in docs:
        p = getattr(d.extraction, attr, None)
        if isinstance(p, Party) and p.name:
            return Party(name=p.name, address=p.address, country=p.country)
    return None


def _build_containers(
    all_docs: list[ExtractedDocument],
    pls: list[ExtractedDocument],
    bls: list[ExtractedDocument],
) -> list[ContainerSummary]:
    ordered_nums: list[str] = []
    for d in [*bls, *pls, *all_docs]:
        for c in d.extraction.container_numbers:
            if c not in ordered_nums:
                ordered_nums.append(c)
        for cd in d.container_details:
            if cd.container_number not in ordered_nums:
                ordered_nums.append(cd.container_number)

    pl_by_c = {cd.container_number: cd for d in pls for cd in d.container_details}
    bl_by_c = {cd.container_number: cd for d in bls for cd in d.container_details}

    # Fallback: aggregate packing-list goods lines per container if container_details absent
    pl_goods_agg: dict[str, dict[str, float]] = {}
    for d in pls:
        w_unit = d.extraction.weight_unit
        for g in d.extraction.goods:
            if not g.container_number:
                continue
            bucket = pl_goods_agg.setdefault(
                g.container_number,
                {"pkgs": 0.0, "net": 0.0, "gross": 0.0, "has_net": 0.0, "has_gross": 0.0},
            )
            if g.package_count is not None:
                bucket["pkgs"] += g.package_count
            n_kg = to_kg(g.net_weight, g.weight_unit or w_unit)
            if n_kg is not None:
                bucket["net"] += n_kg
                bucket["has_net"] = 1.0
            g_kg = to_kg(g.gross_weight, g.weight_unit or w_unit)
            if g_kg is not None:
                bucket["gross"] += g_kg
                bucket["has_gross"] = 1.0

    summaries: list[ContainerSummary] = []
    for cnum in ordered_nums:
        pl_cd = pl_by_c.get(cnum)
        bl_cd = bl_by_c.get(cnum)
        fallback = pl_goods_agg.get(cnum)

        seal = (pl_cd.seal_number if pl_cd and pl_cd.seal_number else None) or (
            bl_cd.seal_number if bl_cd and bl_cd.seal_number else None
        )
        pkg_count: int | None = None
        if pl_cd and pl_cd.package_count is not None:
            pkg_count = pl_cd.package_count
        elif bl_cd and bl_cd.package_count is not None:
            pkg_count = bl_cd.package_count
        elif fallback and fallback["pkgs"] > 0:
            pkg_count = int(round(fallback["pkgs"]))

        net_kg: float | None = None
        if pl_cd and pl_cd.net_weight is not None:
            net_kg = round(to_kg(pl_cd.net_weight, pl_cd.weight_unit) or 0.0, 2)
        elif bl_cd and bl_cd.net_weight is not None:
            net_kg = round(to_kg(bl_cd.net_weight, bl_cd.weight_unit) or 0.0, 2)
        elif fallback and fallback["has_net"]:
            net_kg = round(fallback["net"], 2)

        gross_kg: float | None = None
        if pl_cd and pl_cd.gross_weight is not None:
            gross_kg = round(to_kg(pl_cd.gross_weight, pl_cd.weight_unit) or 0.0, 2)
        elif bl_cd and bl_cd.gross_weight is not None:
            gross_kg = round(to_kg(bl_cd.gross_weight, bl_cd.weight_unit) or 0.0, 2)
        elif fallback and fallback["has_gross"]:
            gross_kg = round(fallback["gross"], 2)

        summaries.append(
            ContainerSummary(
                container_number=cnum,
                seal_number=seal,
                package_count=pkg_count,
                net_weight_kg=net_kg,
                gross_weight_kg=gross_kg,
            )
        )
    return summaries


def _build_goods_summary(
    invoices: list[ExtractedDocument],
    pls: list[ExtractedDocument],
    rates: dict[str, Decimal],
    customer_skus_by_ref: dict[str, str],
) -> list[ShipmentGoodSummary]:
    """Aggregate normalized product lines across commercial invoices (enriched with PL gross)."""
    pl_gross_by_ref: dict[str, tuple[int, float]] = {}
    for pl in pls:
        pl_unit = pl.extraction.weight_unit
        for g in pl.extraction.goods:
            if not g.reference or g.gross_weight is None or g.package_count is None:
                continue
            g_kg = to_kg(g.gross_weight, g.weight_unit or pl_unit)
            if g_kg is None:
                continue
            prev_pkgs, prev_gross = pl_gross_by_ref.get(g.reference, (0, 0.0))
            pl_gross_by_ref[g.reference] = (prev_pkgs + g.package_count, prev_gross + g_kg)

    source_docs = invoices if invoices else pls
    grouped: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for doc in source_docs:
        ccy = doc.extraction.currency
        w_unit = doc.extraction.weight_unit
        for g in doc.extraction.goods:
            ref = g.reference or "UNREFERENCED"
            entry = grouped.setdefault(
                ref,
                {
                    "description": g.description,
                    "pkgs": 0,
                    "pieces": 0,
                    "has_pieces": False,
                    "net_kg": 0.0,
                    "has_net": False,
                    "gross_kg": 0.0,
                    "has_gross": False,
                    "usd": Decimal("0.00"),
                    "has_usd": False,
                },
            )
            if g.package_count is not None:
                entry["pkgs"] += g.package_count
            pcs = compute_pieces(g.reference, g.package_count, g.quantity_pieces)
            if pcs is not None:
                entry["pieces"] += pcs
                entry["has_pieces"] = True
            n_kg = to_kg(g.net_weight, g.weight_unit or w_unit)
            if n_kg is not None:
                entry["net_kg"] += n_kg
                entry["has_net"] = True
            gr_kg = to_kg(g.gross_weight, g.weight_unit or w_unit)
            if gr_kg is not None:
                entry["gross_kg"] += gr_kg
                entry["has_gross"] = True
            if g.total_price is not None and ccy:
                usd_val = to_usd(g.total_price, ccy, rates)
                if usd_val is not None:
                    entry["usd"] += Decimal(str(usd_val))
                    entry["has_usd"] = True

    result: list[ShipmentGoodSummary] = []
    for ref, item in grouped.items():
        gross_out: float | None = round(item["gross_kg"], 2) if item["has_gross"] else None
        if gross_out is None and ref in pl_gross_by_ref:
            pl_pkgs, pl_gr = pl_gross_by_ref[ref]
            if pl_pkgs == item["pkgs"]:
                gross_out = round(pl_gr, 2)
        result.append(
            ShipmentGoodSummary(
                reference=ref,
                customer_sku=customer_skus_by_ref.get(ref),
                description=item["description"],
                package_count=item["pkgs"],
                quantity_pieces=item["pieces"] if item["has_pieces"] else None,
                net_weight_kg=round(item["net_kg"], 2) if item["has_net"] else None,
                gross_weight_kg=gross_out,
                total_price_usd=float(item["usd"]) if item["has_usd"] else None,
            )
        )
    return result


def reconcile_shipment(
    *,
    shipment_id: str,
    tenant_id: str,
    extracted_docs: list[ExtractedDocument],
    reference_data: ReferenceData,
    applied_corrections: list[str] | None = None,
    correction_metrics: list[CrossCheckMetric] | None = None,
    customer_skus_by_ref: dict[str, str] | None = None,
    duration_seconds: float = 0.0,
    usage: ExtractionRunUsage | None = None,
) -> ShipmentRecord:
    """Combine per-document extractions into one normalised, reconciled ShipmentRecord."""
    validate_tenant_id(tenant_id)
    rates = reference_data.rates_to_usd
    skus = customer_skus_by_ref or {}
    metrics: list[CrossCheckMetric] = list(correction_metrics or [])

    invoices = [d for d in extracted_docs if d.extraction.document_type == "commercial_invoice"]
    pls = [d for d in extracted_docs if d.extraction.document_type == "packing_list"]
    bls = [d for d in extracted_docs if d.extraction.document_type == "bill_of_lading"]
    coos = [d for d in extracted_docs if d.extraction.document_type == "certificate_of_origin"]
    coas = [d for d in extracted_docs if d.extraction.document_type == "certificate_of_analysis"]

    transport_order = [*bls, *pls, *invoices, *coos]
    commercial_order = [*invoices, *bls, *pls, *coos]

    invoice_summaries: list[InvoiceSummary] = []
    total_usd_dec = Decimal("0.00")
    for inv_doc in invoices:
        ext = inv_doc.extraction
        inv_no = ext.document_number or (
            ext.invoice_numbers[0] if ext.invoice_numbers else ext.file
        )
        ccy = ext.currency or "USD"
        amt = ext.total_amount or 0.0
        amt_usd = to_usd(amt, ccy, rates) or 0.0
        total_usd_dec += Decimal(str(amt_usd))
        invoice_summaries.append(
            InvoiceSummary(
                invoice_number=inv_no,
                invoice_date=ext.document_date,
                currency=ccy,
                total_amount=amt,
                total_amount_usd=amt_usd,
                incoterms=ext.incoterms,
            )
        )
        if ccy.upper() != "USD":
            rate_val = rates[ccy.upper()]
            metrics.append(
                CrossCheckMetric(
                    field_name=f"invoice[{inv_no}].currency_normalisation",
                    status="CORRECTED",
                    severity="INFO",
                    description=(
                        f"Normalised invoice {inv_no} total {amt:,.2f} {ccy} -> "
                        f"${amt_usd:,.2f} USD at fixed rate 1 {ccy} = {rate_val} USD."
                    ),
                    sources=[_src(inv_doc, f"{amt:.2f} {ccy}")],
                )
            )

    # Record deterministic OCR / container format repair notes
    for doc in extracted_docs:
        for note in doc.normalisation_notes:
            metrics.append(
                CrossCheckMetric(
                    field_name=note.field_name,
                    status="CORRECTED",
                    severity="INFO",
                    description=note.reason,
                    sources=[
                        MetricSource(
                            file=doc.extraction.file,
                            page=note.page,
                            document_type=doc.extraction.document_type,
                            value=note.raw_value,
                        )
                    ],
                )
            )

    containers = _build_containers(extracted_docs, pls, bls)
    goods_summary = _build_goods_summary(invoices, pls, rates, skus)

    # Canonical shipment-level package and weight totals (Invoice precedence -> BL -> PL)
    inv_pkgs = (
        sum(
            d.extraction.total_packages for d in invoices if d.extraction.total_packages is not None
        )
        if any(d.extraction.total_packages is not None for d in invoices)
        else None
    )
    inv_net = (
        round(
            sum(
                to_kg(d.extraction.net_weight, d.extraction.weight_unit) or 0.0
                for d in invoices
                if d.extraction.net_weight is not None
            ),
            2,
        )
        if any(d.extraction.net_weight is not None for d in invoices)
        else None
    )
    inv_gross = (
        round(
            sum(
                to_kg(d.extraction.gross_weight, d.extraction.weight_unit) or 0.0
                for d in invoices
                if d.extraction.gross_weight is not None
            ),
            2,
        )
        if any(d.extraction.gross_weight is not None for d in invoices)
        else None
    )

    bl_pkgs = bls[0].extraction.total_packages if bls else None
    bl_net = to_kg(bls[0].extraction.net_weight, bls[0].extraction.weight_unit) if bls else None
    bl_gross = to_kg(bls[0].extraction.gross_weight, bls[0].extraction.weight_unit) if bls else None
    pl_pkgs = pls[0].extraction.total_packages if pls else None
    pl_net = to_kg(pls[0].extraction.net_weight, pls[0].extraction.weight_unit) if pls else None
    pl_gross = to_kg(pls[0].extraction.gross_weight, pls[0].extraction.weight_unit) if pls else None

    summary = ShipmentSummary(
        mbl_number=_pick_first_str(bls, "mbl_number"),
        carrier_name=_pick_valid_carrier(bls, transport_order),
        vessel_name=_pick_first_str(transport_order, "vessel_name"),
        voyage_number=_pick_first_str(transport_order, "voyage_number"),
        exporter=_pick_party(commercial_order, "exporter"),
        consignee=_pick_party(commercial_order, "consignee"),
        ports_and_destination=PortsAndDestination(
            port_of_loading=_pick_first_str(commercial_order, "port_of_loading"),
            port_of_loading_code=_pick_first_str(commercial_order, "port_of_loading_code"),
            port_of_discharge=_pick_first_str(commercial_order, "port_of_discharge"),
            port_of_discharge_code=_pick_first_str(commercial_order, "port_of_discharge_code"),
        ),
        country_of_origin=_pick_first_str(commercial_order, "country_of_origin"),
        invoices=invoice_summaries,
        containers=containers,
        total_packages=inv_pkgs if inv_pkgs is not None else (bl_pkgs or pl_pkgs),
        net_weight_kg=inv_net if inv_net is not None else (bl_net or pl_net),
        gross_weight_kg=inv_gross if inv_gross is not None else (bl_gross or pl_gross),
        total_amount_usd=float(total_usd_dec) if invoice_summaries else None,
        goods=goods_summary,
        documents=[
            DocumentRef(
                document_type=d.extraction.document_type,
                file=d.extraction.file,
                pages=d.extraction.pages,
                document_number=d.extraction.document_number,
            )
            for d in extracted_docs
        ],
    )

    _run_intra_document_checks(extracted_docs, rates, metrics)
    _run_party_and_routing_checks(extracted_docs, tenant_id, reference_data, metrics)
    _run_quantity_and_weight_checks(invoices, pls, bls, metrics)
    _run_container_checks(invoices, pls, bls, metrics)
    _run_authority_and_coverage_checks(invoices, pls, bls, coos, coas, metrics)

    u = usage or ExtractionRunUsage()
    record = ShipmentRecord(
        shipment_id=shipment_id,
        tenant_id=tenant_id,
        shipment_summary=summary,
        cross_check_metrics=metrics,
        applied_corrections=list(applied_corrections or []),
        run_stats=RunStats(
            duration_seconds=round(duration_seconds, 3),
            llm_calls=u.llm_calls,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            estimated_cost_usd=round(u.estimated_cost_usd, 6),
        ),
    )

    try:
        jsonschema.validate(
            instance=record.model_dump(mode="json"),
            schema=reference_data.shipment_schema,
        )
    except jsonschema.ValidationError as exc:
        raise SchemaValidationError(
            f"ShipmentRecord failed schema validation for {shipment_id}: {exc.message}"
        ) from exc
    return record


def _run_intra_document_checks(
    docs: list[ExtractedDocument],
    rates: dict[str, Decimal],
    metrics: list[CrossCheckMetric],
) -> None:
    for doc in docs:
        ext = doc.extraction
        page = ext.pages[0] if ext.pages else 1

        # 1. Excel intra-workbook sheet discrepancies
        for sd in doc.sheet_discrepancies:
            unit_lbl = f" {sd.unit}" if sd.unit else ""
            metrics.append(
                CrossCheckMetric(
                    field_name=f"intra_document.{sd.field_name}",
                    status="MISMATCH",
                    severity="CRITICAL",
                    description=(
                        f"Worksheet conflict inside {ext.file}: "
                        f"{sd.primary_sheet}!{sd.primary_cell} states "
                        f"{sd.primary_value:g}{unit_lbl} vs "
                        f"{sd.secondary_sheet}!{sd.secondary_cell} = "
                        f"{sd.secondary_value:g}{unit_lbl} "
                        f"(diff {abs(sd.secondary_value - sd.primary_value):g}{unit_lbl})."
                    ),
                    sources=[
                        MetricSource(
                            file=ext.file,
                            page=1,
                            document_type=ext.document_type,
                            value=f"{sd.primary_sheet}!{sd.primary_cell}={sd.primary_value:g}",
                        ),
                        MetricSource(
                            file=ext.file,
                            page=2,
                            document_type=ext.document_type,
                            value=f"{sd.secondary_sheet}!{sd.secondary_cell}={sd.secondary_value:g}",
                        ),
                    ],
                )
            )

        # 2. Invoice line-item arithmetic check
        if ext.document_type == "commercial_invoice" and ext.total_amount is not None and ext.goods:
            ccy = ext.currency or "USD"
            priced_lines = [g.total_price for g in ext.goods if g.total_price is not None]
            if len(priced_lines) == len(ext.goods):
                line_sum = sum(priced_lines)
                if not amounts_equal(line_sum, ccy, ext.total_amount, ccy, rates):
                    metrics.append(
                        CrossCheckMetric(
                            field_name=f"invoice[{ext.document_number}].total_amount",
                            status="MISMATCH",
                            severity="CRITICAL",
                            description=(
                                f"Invoice {ext.document_number} line sum ({line_sum:,.2f} {ccy}) "
                                f"!= stated total ({ext.total_amount:,.2f} {ccy})."
                            ),
                            sources=[_src(doc, ext.total_amount)],
                        )
                    )

        # 3. Missing expected document fields
        for mf in ext.missing_fields:
            metrics.append(
                CrossCheckMetric(
                    field_name=f"{ext.document_type}.{mf}",
                    status="MISSING",
                    severity="WARNING",
                    description=(
                        f"Expected field {mf!r} is missing on {ext.document_type} "
                        f"{ext.document_number or ext.file}."
                    ),
                    sources=[
                        MetricSource(
                            file=ext.file,
                            page=page,
                            document_type=ext.document_type,
                            value=None,
                        )
                    ],
                )
            )

        # 4. Severe visual occlusion / low field confidence (< 0.80) unless corroborated
        corroborated_cntrs = (
            sum(
                1 for d in docs if set(d.extraction.container_numbers) == set(ext.container_numbers)
            )
            >= 2
            if ext.container_numbers
            else False
        )
        for conf_key, conf_val in ext.field_confidence.items():
            if conf_val < LOW_CONFIDENCE_THRESHOLD:
                if conf_key == "container_numbers" and corroborated_cntrs:
                    continue
                metrics.append(
                    CrossCheckMetric(
                        field_name=f"{ext.document_type}.{conf_key}",
                        status="NEEDS_REVIEW",
                        severity="WARNING",
                        description=(
                            f"Low confidence ({conf_val:.2f} < {LOW_CONFIDENCE_THRESHOLD:.2f}) "
                            f"on {conf_key!r} in {ext.file} (stamp, skew, or scan occlusion)."
                        ),
                        sources=[
                            MetricSource(
                                file=ext.file,
                                page=page,
                                document_type=ext.document_type,
                                value=f"confidence={conf_val:.2f}",
                            )
                        ],
                    )
                )


def _run_party_and_routing_checks(
    docs: list[ExtractedDocument],
    tenant_id: str,
    ref: ReferenceData,
    metrics: list[CrossCheckMetric],
) -> None:
    exp_docs = [d for d in docs if d.extraction.exporter and d.extraction.exporter.name]
    if len(exp_docs) >= 2:
        base_name = exp_docs[0].extraction.exporter.name  # type: ignore[union-attr]
        all_ok = all(
            entities_equal(base_name, d.extraction.exporter.name)  # type: ignore[union-attr]
            for d in exp_docs[1:]
        )
        metrics.append(
            CrossCheckMetric(
                field_name="exporter.name",
                status="MATCH" if all_ok else "MISMATCH",
                severity="INFO" if all_ok else "CRITICAL",
                description=(
                    f"Exporter legal entity matches across {len(exp_docs)} documents "
                    f"({base_name!r}, accounting for legal-suffix/case variations)."
                    if all_ok
                    else "Exporter legal entity differs across shipment documents."
                ),
                sources=[_src(d, d.extraction.exporter.name) for d in exp_docs],  # type: ignore[union-attr]
            )
        )

    cons_docs = [d for d in docs if d.extraction.consignee and d.extraction.consignee.name]
    tenant_expected = (ref.tenants.get(tenant_id) or {}).get("name")
    if cons_docs:
        base_cons = cons_docs[0].extraction.consignee.name  # type: ignore[union-attr]
        docs_agree = all(
            entities_equal(base_cons, d.extraction.consignee.name)  # type: ignore[union-attr]
            for d in cons_docs[1:]
        )
        tenant_ok = True if not tenant_expected else entities_equal(base_cons, tenant_expected)
        ok = docs_agree and tenant_ok
        metrics.append(
            CrossCheckMetric(
                field_name="consignee.name",
                status="MATCH" if ok else "MISMATCH",
                severity="INFO" if ok else "CRITICAL",
                description=(
                    f"Consignee matches across {len(cons_docs)} docs and tenant "
                    f"{tenant_id!r} ({base_cons!r})."
                    if ok
                    else (
                        f"Consignee mismatch across docs or against tenant "
                        f"{tenant_id!r} ({tenant_expected!r})."
                    )
                ),
                sources=[_src(d, d.extraction.consignee.name) for d in cons_docs],  # type: ignore[union-attr]
            )
        )

    pod_docs = [d for d in docs if d.extraction.port_of_discharge_code]
    if len(pod_docs) >= 2:
        codes = {d.extraction.port_of_discharge_code for d in pod_docs}
        ok = len(codes) == 1
        metrics.append(
            CrossCheckMetric(
                field_name="ports_and_destination.port_of_discharge_code",
                status="MATCH" if ok else "MISMATCH",
                severity="INFO" if ok else "CRITICAL",
                description=(
                    f"Port of discharge UN/LOCODE ({next(iter(codes))}) matches "
                    f"across {len(pod_docs)} documents."
                    if ok
                    else (f"Conflicting ports of discharge: {sorted(c for c in codes if c)}.")
                ),
                sources=[_src(d, d.extraction.port_of_discharge_code) for d in pod_docs],
            )
        )

    # Carrier role-sanity & cross-document check (Bill of Lading is authoritative)
    already_logged_files = {
        n_src.file
        for m in metrics
        if m.field_name == "carrier_name" and m.status == "CORRECTED"
        for n_src in m.sources
    }
    valid_carrier_docs: list[ExtractedDocument] = []
    for d in docs:
        cname = d.extraction.carrier_name
        if not cname:
            continue
        if is_customs_broker_entity(cname):
            if d.extraction.file not in already_logged_files:
                metrics.append(
                    CrossCheckMetric(
                        field_name="carrier_name",
                        status="CORRECTED",
                        severity="INFO",
                        description=(
                            f"Ignored non-carrier party {cname!r} on {d.extraction.document_type} "
                            f"{d.extraction.file} (customs broker / notify party, not carrier)."
                        ),
                        sources=[_src(d, cname)],
                    )
                )
        else:
            valid_carrier_docs.append(d)

    if len(valid_carrier_docs) >= 2:
        base_carrier = valid_carrier_docs[0].extraction.carrier_name
        carriers_ok = all(
            entities_equal(base_carrier, d.extraction.carrier_name) for d in valid_carrier_docs[1:]
        )
        metrics.append(
            CrossCheckMetric(
                field_name="carrier_name",
                status="MATCH" if carriers_ok else "MISMATCH",
                severity="INFO" if carriers_ok else "WARNING",
                description=(
                    f"Carrier matches across {len(valid_carrier_docs)} docs ({base_carrier!r})."
                    if carriers_ok
                    else "Conflicting carrier_name across documents; B/L takes precedence."
                ),
                sources=[_src(d, d.extraction.carrier_name) for d in valid_carrier_docs],
            )
        )


def _run_quantity_and_weight_checks(
    invoices: list[ExtractedDocument],
    pls: list[ExtractedDocument],
    bls: list[ExtractedDocument],
    metrics: list[CrossCheckMetric],
) -> None:
    # 1. Shipment-wide package count (exact integer equality required)
    pkg_points: list[tuple[str, int, list[MetricSource]]] = []
    if invoices and all(d.extraction.total_packages is not None for d in invoices):
        inv_sum = sum(d.extraction.total_packages or 0 for d in invoices)
        pkg_points.append(
            ("invoices", inv_sum, [_src(d, d.extraction.total_packages) for d in invoices])
        )
    for pl in pls:
        if pl.extraction.total_packages is not None:
            pkg_points.append(
                (
                    "packing_list",
                    pl.extraction.total_packages,
                    [_src(pl, pl.extraction.total_packages)],
                )
            )
    for bl in bls:
        if bl.extraction.total_packages is not None:
            pkg_points.append(
                (
                    "bill_of_lading",
                    bl.extraction.total_packages,
                    [_src(bl, bl.extraction.total_packages)],
                )
            )

    if len(pkg_points) >= 2:
        vals = {v for _, v, _ in pkg_points}
        srcs = [s for _, _, sl in pkg_points for s in sl]
        ok = len(vals) == 1
        summary_str = ", ".join(f"{lbl}={v} CTN" for lbl, v, _ in pkg_points)
        metrics.append(
            CrossCheckMetric(
                field_name="total_packages",
                status="MATCH" if ok else "MISMATCH",
                severity="INFO" if ok else "CRITICAL",
                description=(
                    f"Total package count matches across documents ({summary_str})."
                    if ok
                    else f"Package count mismatch across shipment documents ({summary_str})."
                ),
                sources=srcs,
            )
        )

    # 2. Shipment-wide net weight & gross weight (converted to KG, tolerance max(0.5%, 5 kg))
    for field_attr, metric_name, label in (
        ("net_weight", "net_weight_kg", "Net weight"),
        ("gross_weight", "gross_weight_kg", "Gross weight"),
    ):
        w_points: list[tuple[str, float, list[MetricSource]]] = []
        if invoices and all(getattr(d.extraction, field_attr) is not None for d in invoices):
            inv_kg = sum(
                to_kg(getattr(d.extraction, field_attr), d.extraction.weight_unit) or 0.0
                for d in invoices
            )
            w_points.append(
                (
                    "invoices",
                    round(inv_kg, 2),
                    [
                        _src(d, f"{getattr(d.extraction, field_attr):g} {d.extraction.weight_unit}")
                        for d in invoices
                    ],
                )
            )
        for pl in pls:
            raw_w = getattr(pl.extraction, field_attr)
            if raw_w is not None:
                kg = round(to_kg(raw_w, pl.extraction.weight_unit) or 0.0, 2)
                w_points.append(
                    ("packing_list", kg, [_src(pl, f"{raw_w:g} {pl.extraction.weight_unit}")])
                )
        for bl in bls:
            raw_w = getattr(bl.extraction, field_attr)
            if raw_w is not None:
                kg = round(to_kg(raw_w, bl.extraction.weight_unit) or 0.0, 2)
                w_points.append(
                    ("bill_of_lading", kg, [_src(bl, f"{raw_w:g} {bl.extraction.weight_unit}")])
                )

        if len(w_points) >= 2:
            all_pairs_equal = all(
                weights_equal(w_points[i][1], w_points[j][1])
                for i in range(len(w_points))
                for j in range(i + 1, len(w_points))
            )
            srcs = [s for _, _, sl in w_points for s in sl]
            pts_desc = ", ".join(f"{lbl}={kg:,.2f} kg" for lbl, kg, _ in w_points)
            metrics.append(
                CrossCheckMetric(
                    field_name=metric_name,
                    status="MATCH" if all_pairs_equal else "MISMATCH",
                    severity="INFO" if all_pairs_equal else "CRITICAL",
                    description=(
                        f"{label} reconciles within tolerance (<= max(0.5%, 5 kg)) "
                        f"after KG conversion ({pts_desc})."
                        if all_pairs_equal
                        else (
                            f"{label} discrepancy exceeds tolerance (max(0.5%, 5 kg)) "
                            f"across documents ({pts_desc})."
                        )
                    ),
                    sources=srcs,
                )
            )

    # 3. Per-product net weight check between aggregated Invoices and Packing List
    if invoices and pls:
        inv_by_ref: dict[str, tuple[int, float, list[MetricSource]]] = {}
        for inv in invoices:
            u = inv.extraction.weight_unit
            for g in inv.extraction.goods:
                if not g.reference or g.net_weight is None or g.package_count is None:
                    continue
                kg = to_kg(g.net_weight, g.weight_unit or u) or 0.0
                p_cnt, prev_kg, prev_s = inv_by_ref.get(g.reference, (0, 0.0, []))
                inv_by_ref[g.reference] = (
                    p_cnt + g.package_count,
                    prev_kg + kg,
                    [*prev_s, _src(inv, f"{g.net_weight:g} {g.weight_unit or u}")],
                )

        pl_by_ref: dict[str, tuple[int, float, list[MetricSource]]] = {}
        for pl in pls:
            u = pl.extraction.weight_unit
            for g in pl.extraction.goods:
                if not g.reference or g.net_weight is None or g.package_count is None:
                    continue
                kg = to_kg(g.net_weight, g.weight_unit or u) or 0.0
                p_cnt, prev_kg, prev_s = pl_by_ref.get(g.reference, (0, 0.0, []))
                pl_by_ref[g.reference] = (
                    p_cnt + g.package_count,
                    prev_kg + kg,
                    [*prev_s, _src(pl, f"{g.net_weight:g} {g.weight_unit or u}")],
                )

        for ref, (i_pkgs, i_kg, i_srcs) in inv_by_ref.items():
            if ref not in pl_by_ref:
                continue
            p_pkgs, p_kg, p_srcs = pl_by_ref[ref]
            if i_pkgs != p_pkgs or not weights_equal(i_kg, p_kg):
                metrics.append(
                    CrossCheckMetric(
                        field_name=f"goods[{ref}].net_weight_kg",
                        status="MISMATCH",
                        severity="CRITICAL",
                        description=(
                            f"SKU {ref} mismatch: Invoice(s) ({i_pkgs} CTN, {i_kg:,.2f} kg net) "
                            f"vs Packing List ({p_pkgs} CTN, {p_kg:,.2f} kg net; "
                            f"diff {abs(i_kg - p_kg):,.2f} kg)."
                        ),
                        sources=[*i_srcs, *p_srcs],
                    )
                )


def _run_container_checks(
    invoices: list[ExtractedDocument],
    pls: list[ExtractedDocument],
    bls: list[ExtractedDocument],
    metrics: list[CrossCheckMetric],
) -> None:
    sets: list[tuple[str, set[str], list[MetricSource]]] = []
    if invoices:
        inv_cntrs = {c for d in invoices for c in d.extraction.container_numbers}
        if inv_cntrs:
            sets.append(
                (
                    "invoices",
                    inv_cntrs,
                    [
                        _src(d, d.extraction.container_numbers)
                        for d in invoices
                        if d.extraction.container_numbers
                    ],
                )
            )
    for pl in pls:
        if pl.extraction.container_numbers:
            sets.append(
                (
                    "packing_list",
                    set(pl.extraction.container_numbers),
                    [_src(pl, pl.extraction.container_numbers)],
                )
            )
    for bl in bls:
        if bl.extraction.container_numbers:
            sets.append(
                (
                    "bill_of_lading",
                    set(bl.extraction.container_numbers),
                    [_src(bl, bl.extraction.container_numbers)],
                )
            )

    if len(sets) >= 2:
        base_set = sets[0][1]
        ok = all(s == base_set for _, s, _ in sets[1:])
        srcs = [src for _, _, sl in sets for src in sl]
        metrics.append(
            CrossCheckMetric(
                field_name="containers",
                status="MATCH" if ok else "MISMATCH",
                severity="INFO" if ok else "CRITICAL",
                description=(
                    f"Container set {sorted(base_set)} matches across shipment documents."
                    if ok
                    else "Container number sets differ across shipment documents."
                ),
                sources=srcs,
            )
        )

    # Per-container package & gross-weight check between Packing List and B/L
    if pls and bls:
        pl_map = {c.container_number: c for d in pls for c in d.container_details}
        bl_map = {c.container_number: c for d in bls for c in d.container_details}
        common = sorted(set(pl_map) & set(bl_map))
        if common:
            mismatches: list[str] = []
            for cnum in common:
                pc, bc = pl_map[cnum], bl_map[cnum]
                if (
                    pc.package_count is not None
                    and bc.package_count is not None
                    and pc.package_count != bc.package_count
                ):
                    mismatches.append(
                        f"{cnum} packages PL={pc.package_count} vs BL={bc.package_count}"
                    )
                p_gr = to_kg(pc.gross_weight, pc.weight_unit)
                b_gr = to_kg(bc.gross_weight, bc.weight_unit)
                if p_gr is not None and b_gr is not None and not weights_equal(p_gr, b_gr):
                    mismatches.append(f"{cnum} gross PL={p_gr:.2f}kg vs BL={b_gr:.2f}kg")
            metrics.append(
                CrossCheckMetric(
                    field_name="containers.per_container_reconciliation",
                    status="MISMATCH" if mismatches else "MATCH",
                    severity="CRITICAL" if mismatches else "INFO",
                    description=(
                        f"Per-container seals, packages, and KG gross weights "
                        f"match across {common}."
                        if not mismatches
                        else (
                            f"Per-container mismatch between PL and B/L: {'; '.join(mismatches)}."
                        )
                    ),
                    sources=[
                        _src(pls[0], [pl_map[c].model_dump() for c in common]),
                        _src(bls[0], [bl_map[c].model_dump() for c in common]),
                    ],
                )
            )


def _run_authority_and_coverage_checks(
    invoices: list[ExtractedDocument],
    pls: list[ExtractedDocument],
    bls: list[ExtractedDocument],
    coos: list[ExtractedDocument],
    coas: list[ExtractedDocument],
    metrics: list[CrossCheckMetric],
) -> None:
    inv_by_num: dict[str, ExtractedDocument] = {}
    for inv in invoices:
        num = inv.extraction.document_number or (
            inv.extraction.invoice_numbers[0]
            if inv.extraction.invoice_numbers
            else inv.extraction.file
        )
        inv_by_num[num] = inv

    # 1. Core clearance document presence checks
    if not bls:
        metrics.append(
            CrossCheckMetric(
                field_name="document_coverage.bill_of_lading",
                status="MISSING",
                severity="WARNING",
                description=(
                    "No Bill of Lading provided for shipment; "
                    "transport/MBL details cannot be verified."
                ),
                sources=[],
            )
        )

    if not coos:
        metrics.append(
            CrossCheckMetric(
                field_name="document_coverage.certificate_of_origin",
                status="MISSING",
                severity="WARNING",
                description="No Certificate of Origin provided for shipment.",
                sources=[],
            )
        )
    else:
        covered_invoices: set[str] = set()
        for coo in coos:
            ext = coo.extraction
            ref_invs = [inv_by_num[n] for n in ext.invoice_numbers if n in inv_by_num]
            for n in ext.invoice_numbers:
                covered_invoices.add(n)

            # Scope-aware COO check: compare against referenced invoice(s), not blind shipment total
            target_invs = ref_invs if ref_invs else invoices
            if target_invs:
                exp_pkgs = sum(d.extraction.total_packages or 0 for d in target_invs)
                exp_net = sum(
                    to_kg(d.extraction.net_weight, d.extraction.weight_unit) or 0.0
                    for d in target_invs
                )
                coo_net = to_kg(ext.net_weight, ext.weight_unit)
                pkg_ok = ext.total_packages is None or ext.total_packages == exp_pkgs
                net_ok = coo_net is None or weights_equal(coo_net, exp_net)
                ok = pkg_ok and net_ok
                scope_lbl = ", ".join(
                    d.extraction.document_number or d.extraction.file for d in target_invs
                )
                metrics.append(
                    CrossCheckMetric(
                        field_name=f"coo[{ext.document_number}].reconciliation",
                        status="MATCH" if ok else "MISMATCH",
                        severity="INFO" if ok else "CRITICAL",
                        description=(
                            f"COO {ext.document_number} matches referenced invoice(s) "
                            f"{scope_lbl} ({ext.total_packages} CTN, {coo_net:,.2f} kg net)."
                            if ok
                            else (
                                f"COO {ext.document_number} disagrees with referenced "
                                f"invoice(s) {scope_lbl}."
                            )
                        ),
                        sources=[
                            _src(coo, f"{ext.total_packages} CTN / {coo_net} kg"),
                            *[_src(d, f"{d.extraction.total_packages} CTN") for d in target_invs],
                        ],
                    )
                )

        uncovered = [num for num in inv_by_num if num not in covered_invoices]
        if uncovered and any(c.extraction.invoice_numbers for c in coos):
            uncov_docs = [inv_by_num[n] for n in uncovered]
            uncov_cntrs = sorted({c for d in uncov_docs for c in d.extraction.container_numbers})
            uncov_pkgs = sum(d.extraction.total_packages or 0 for d in uncov_docs)
            metrics.append(
                CrossCheckMetric(
                    field_name="document_coverage.certificate_of_origin",
                    status="MISSING",
                    severity="WARNING",
                    description=(
                        f"Missing Certificate of Origin coverage for invoice(s) {uncovered} "
                        f"({uncov_pkgs} CTN, container(s) {uncov_cntrs}); "
                        f"existing COO covers only {sorted(covered_invoices)}."
                    ),
                    sources=[
                        *[_src(c, c.extraction.invoice_numbers) for c in coos],
                        *[_src(d, d.extraction.document_number) for d in uncov_docs],
                    ],
                )
            )

    # 2. Certificate of Analysis lot-coverage check (never compare 2 kg lab samples to cargo weight)
    cargo_lots: dict[str, list[MetricSource]] = {}
    for d in [*invoices, *pls]:
        for g in d.extraction.goods:
            if g.lot_number:
                cargo_lots.setdefault(g.lot_number, []).append(_src(d, g.lot_number))

    if not coas:
        metrics.append(
            CrossCheckMetric(
                field_name="document_coverage.certificate_of_analysis",
                status="MISSING",
                severity="WARNING",
                description=(
                    f"No Certificate of Analysis provided for lot(s) {sorted(cargo_lots)}."
                    if cargo_lots
                    else "No Certificate of Analysis provided for shipment."
                ),
                sources=[],
            )
        )
    elif cargo_lots:
        coa_lots = {g.lot_number for c in coas for g in c.extraction.goods if g.lot_number}
        missing_lots = sorted(set(cargo_lots) - coa_lots)
        metrics.append(
            CrossCheckMetric(
                field_name="coa_lot_coverage",
                status="MISSING" if missing_lots else "MATCH",
                severity="WARNING" if missing_lots else "INFO",
                description=(
                    f"Certificate of Analysis covers all {len(cargo_lots)} lots "
                    f"{sorted(cargo_lots)}."
                    if not missing_lots
                    else (
                        f"Certificate of Analysis is missing lot(s) {missing_lots} "
                        f"(covered: {sorted(coa_lots)})."
                    )
                ),
                sources=[
                    *[_src(c, sorted(coa_lots)) for c in coas],
                    *[srcs[0] for srcs in cargo_lots.values()],
                ],
            )
        )
