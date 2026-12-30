# Citebase

Document answers with citations you can check. When the documents do not
support an answer, Citebase refuses instead of guessing.

I built Citebase for a simple problem. A shipment packet is a pile of
messy documents: digital PDFs, scanned PDFs, angled phone photos with
stamps, skewed low-contrast scans, multi-sheet Excel workbooks with
formulas. Someone has to turn that pile into one clean record, flag the
problems that matter, and prove every value came from a source.

![The problem: stamped photos, skewed scans, mixed units and currencies, a separator page, and sheets that disagree](docs/assets/problem.gif)

Citebase does that. It extracts each document into a schema-validated
record, grounds every field to its source, normalises currencies and
weights, reconciles documents against each other at the right scope,
and learns from user corrections without ever leaking one tenant's data
into another tenant's results.

![The solution: intake gate, extraction grounded to source, conflicts cited on both sides, measured evaluation, cited answers and refusal](docs/assets/solution.gif)

The solution runs the Alder packet through the pipeline with the
offline deterministic engine. Static frames are in
`docs/assets/problem-poster.png` and `docs/assets/solution-poster.png`.

## Quickstart, offline first

No API keys. No network. The deterministic engine reads born-digital
PDFs and spreadsheets, and flags scans and photos for a vision engine
instead of inventing values for them.

```bash
pip install -e . pytest
make demo        # both demo tenants, deterministic engine
make eval        # score extractions against golden/
make scenario    # correction learning replay with tenant isolation
make test        # 80 tests
make ui          # five-stage demo UI at http://127.0.0.1:8765
```

For scans and photos, add a vision engine. Set one provider key in
`.env` (see `.env.example`) for cloud extraction, or run on-device MLX
models on Apple Silicon with `pip install -e ".[local]"`. The engine
choice is a flag: `--engine deterministic|cloud|mlx|ocr`.

## What the demo shows

Two fictional tenants, Alder and Vine Imports and Copperline
Provisions, receive packets from the same fictional exporter. Every
company, number and document in `documents/` is synthetic, generated
by `tools/generate_packets.py`. Regenerate them any time with
`make packets`.

The Alder packet has a dense digital invoice, a stamped and
hand-corrected invoice photo in EUR, a formatted packing-list workbook
whose retyped summary sheet disagrees with its detail sheet, a faded
bill of lading scan, and a three-page forwarder bundle: certificate of
origin, certificate of analysis, and a separator sheet that is not a
trade document. The Copperline packet has a digital invoice and a
skewed, faded packing-list scan with warehouse tick marks. Weights
appear in kg and lb, amounts in USD and EUR, and a few discrepancies
are planted on purpose: a summary-sheet weight conflict, almonds on
the packing list but not the invoice, a handwritten quantity query,
and a second invoice issued after the bill of lading was cut.

Measured on this machine, offline, deterministic engine:

- Golden evaluation: 76 of 76 fields correct across the two digital
  invoices, strict and rule-based. That is exactness on labelled
  synthetic documents. It proves the pipeline, not real-world accuracy.
- Grounding coverage: 0.94 of populated fields on the digital invoice,
  grounded to text lines. 1.00 on the packing list, grounded to exact
  Sheet!Cell coordinates.
- The summary-sheet conflict is caught as a critical finding with both
  cells cited. Net weight 17,800 kg in the detail sheet against
  17,400 kg in the summary.
- Correction replay: a verified SKU rule applies for Alder and Vine, an
  unverified correction is skipped, and Copperline's own SKU rule never
  appears in Alder and Vine results, across six steps.
- 80 tests pass offline. Cost per demo packet: zero model calls.

## How it works

Five stages, each inspectable in the UI.

1. Intake. Seven named trade signals gate each document. Random photos
   and unrelated screenshots are rejected before extraction.
2. Preprocess. Scans and photos are deskewed and enhanced, with
   before and after metrics. Born-digital PDFs bypass warping.
3. Extraction and grounding. Engines route by document kind:
   deterministic for spreadsheets and digital PDFs, vision models for
   scans and photos, on-device MLX where available. Every field
   carries provenance: Sheet!Cell, text line, or OCR bounding box.
   Derived values are marked inferred, never presented as literal.
4. Normalisation and reconciliation. Currencies convert to USD,
   weights to kilograms, container numbers pass ISO 6346 check-digit
   validation, entity names canonicalise across legal suffixes and
   abbreviations. Cross-checks run at document scope and packet scope
   separately, so partial coverage does not create false alarms.
5. Evaluation. Extractions score field by field against reference
   answers, with business-rule equivalence for amounts, weights and
   entity names. The evaluator exits non-zero below threshold.

Corrections sit across all five stages. A three-tier gate decides what
may be learned. Verified allowlisted fields can become standing rules.
Price and weight corrections must pin to one document. Unverified
corrections are never applied. Stores, caches and outputs partition by
tenant in code.

![Trust: corrections learned per tenant, isolation across a six-step replay, and explicit refusal on unsupported questions](docs/assets/trust.gif)

Questions over extracted documents cite their source or refuse:

```text
total_amount: 51060.0 [D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf page 1]
I cannot answer that from these documents. No supporting evidence was
found, so I will not guess.
```

## Adapting it to a new tenant or domain

The engine is generic. The domain lives in configuration:

- `reference/tenants.json`: tenant registry.
- `reference/business_rules.md`: tolerances, packing rules, correction policy.
- `reference/exchange_rates.json`: fixed conversion rates.
- `reference/schemas/`: JSON schemas for extractions and records.
- `reference/corrections_scenario.json`: correction replay definition.
- `documents/` and `golden/`: your packets and reference answers.

A new logistics tenant is new configuration and new packets. A new
document domain, claims or invoices or compliance packs, is new
schemas, new expected fields per document type in `citebase/config.py`,
and new reconciliation rules. The intake gate, grounding, tenant
isolation, correction gate and evaluator carry over unchanged.

## Limitations

I would rather state these plainly.

- The deterministic engine reads text layers and spreadsheet cells. It
  does not read scans or photos. Those need a vision engine, and
  offline they are flagged, not extracted.
- Grounding for digital PDFs cites the carrying text line with an
  estimated box. It is not sub-pixel OCR grounding. Scan grounding
  uses macOS Vision OCR where available.
- The demo packets are synthetic and labelled. Golden scores on them
  do not transfer to real document mess.
- The UI is a single-process demo server. It is not hardened for
  multi-user deployment.
- Exchange rates are fixed configuration, not a live feed. That is
  deliberate for reproducibility, and wrong for production pricing.

## Layout

```text
citebase/     engine: intake, extractors, grounding, normalise,
              reconcile, corrections, deterministic, qa
documents/    synthetic demo packets for two tenants
golden/       reference answers for the digital invoices
reference/    tenants, rules, rates, schemas, correction scenario
tools/        packet generator
tests/        80 offline tests
ui/           five-stage demo UI
docs/adr/     architecture decisions
```

MIT licence. Built by Himal Mangla.
