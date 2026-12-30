# ADR 003: Tenant isolation and safe learning

Corrections are valuable and dangerous. A correction learned for one
customer must never change another customer's results, and a price
correction must never generalise across documents.

Decision: partition corrections, caches and outputs by tenant in code,
not in prompts. A three-tier gate classifies each correction. Verified
allowlisted fields may become standing rules. Transaction-specific
fields must be pinned to one document. Unverified corrections are
never applied. Every decision is audited with a reason.

Trade-off: slower learning. The gain is that learning is safe to ship.
