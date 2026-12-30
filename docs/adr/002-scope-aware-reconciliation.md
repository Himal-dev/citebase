# ADR 002: Scope-aware reconciliation

The same fact appears in several documents at different scopes: one
invoice, one packing list, the whole packet. Comparing totals without
scope creates false alarms.

Decision: reconcile at the scope each document claims. Line items check
against their document total. Document totals check against packet
totals only when coverage is complete. Intra-workbook sheet conflicts
are reported separately from cross-document conflicts. Every finding
carries its sources, severity and a plain reason.

Trade-off: more rules to write. The gain is fewer false criticals,
which is what makes operators trust the findings that remain.
