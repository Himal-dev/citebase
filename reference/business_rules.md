# Business rules (sample tenant configuration)

These rules ship as editable configuration, not code. A new tenant or
domain replaces this file, the tenant registry, the exchange rates and
the JSON schemas. The engine stays the same.

- Weights normalise to kilograms. 1 LB = 0.45359237 KG. 1 MT = 1000 KG.
- Amounts normalise to USD with the fixed rates in exchange_rates.json.
- Packing rule: reference KV-DT-500 packs 12 pieces per carton.
  Every other reference packs 1 piece per carton unless the document
  states a piece count.
- Weight tolerance: 0.5 percent relative, minimum 5 KG absolute.
- Amount tolerance: 0.01 in the same currency, 0.05 USD after conversion.
- A correction becomes a standing rule only when it is verified and
  touches an allowlisted field. Price and weight corrections must be
  pinned to one document. Unverified corrections are never applied.
- Corrections, extraction caches and outputs are partitioned by tenant.
  One tenant never sees another tenant's data.
