"""Cited answers, refusal, and offline deterministic extraction."""

from __future__ import annotations

from pathlib import Path

from citebase.deterministic import DeterministicExtractor
from citebase.qa import answer_question

ALDER = Path("documents/packet_alder")


def test_cited_answer_and_refusal() -> None:
    docs, _ = DeterministicExtractor().extract_file(
        ALDER / "D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf", "alder_vine"
    )
    answer = answer_question("What is the total amount?", docs)
    assert "51060" in answer
    assert "D-01_Commercial_Invoice_KAV-INV-2027-0117.pdf" in answer
    refusal = answer_question("What is the CEO's favourite colour?", docs)
    assert "will not guess" in refusal


def test_scan_placeholder_refuses_to_invent() -> None:
    docs, usage = DeterministicExtractor().extract_file(
        ALDER / "D-04_Bill_of_Lading_TRLV8841207_scan.pdf", "alder_vine"
    )
    assert docs[0].extraction.document_type == "other"
    assert docs[0].extraction.mbl_number is None
    assert usage.llm_calls == 0
