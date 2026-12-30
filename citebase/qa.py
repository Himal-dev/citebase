"""Cited answers over extracted documents, with explicit refusal."""

from __future__ import annotations

from citebase.models import ExtractedDocument

_FIELDS = {
    "total amount": "total_amount",
    "invoice number": "document_number",
    "document number": "document_number",
    "net weight": "net_weight",
    "gross weight": "gross_weight",
    "total packages": "total_packages",
    "incoterms": "incoterms",
    "currency": "currency",
    "date": "document_date",
}


def answer_question(question: str, docs: list[ExtractedDocument]) -> str:
    """Answer from extracted fields only. Cite the source or refuse."""
    q = question.lower()
    for phrase, field in _FIELDS.items():
        if phrase in q:
            for doc in docs:
                value = getattr(doc.extraction, field, None)
                if value is not None:
                    pages = ",".join(str(p) for p in doc.extraction.pages)
                    return f"{field}: {value} [{doc.extraction.file} page {pages}]"
            break
    return (
        "I cannot answer that from these documents. "
        "No supporting evidence was found, so I will not guess."
    )
