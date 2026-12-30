# ADR 001: Routed extraction

Documents arrive as digital PDFs, scanned PDFs, photos and spreadsheets.
No single extractor is right for all of them.

Decision: route by intake signals. Spreadsheets parse deterministically
with openpyxl, preserving sheet names, cell coordinates and formulas.
Born-digital PDFs can use the deterministic text-layer engine offline.
Scans and photos go to a vision model engine, cloud or on-device.
Every engine returns the same schema-validated extraction shape, so
reconciliation, grounding and evaluation do not care which engine ran.

Trade-off: more engines to maintain. The gain is honest failure. A scan
with no vision engine available is flagged for review instead of being
filled with invented values.
