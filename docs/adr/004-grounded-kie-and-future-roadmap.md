# ADR 004: Grounded extraction

An extracted value without provenance cannot be checked. Reviewers need
to see where each value came from.

Decision: ground every field. Spreadsheet values cite Sheet!Cell.
Digital PDF values cite the text line that carries them. Scans and
photos cite OCR bounding boxes where an OCR engine is available.
Derived values, such as a port code inferred from a port name, are
marked inferred rather than presented as literal matches.

Roadmap: layout-aware grounding for scans on all platforms, and a
hosted static demo of the staged UI.
