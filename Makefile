PYTHON ?= python3

.PHONY: setup test demo scenario eval ui check packets

setup:
	pip install -e . pytest

test:
	$(PYTHON) -m pytest -q

packets:
	$(PYTHON) tools/generate_packets.py

demo:
	$(PYTHON) run.py --tenant alder_vine --shipment documents/packet_alder --out out --engine deterministic
	$(PYTHON) run.py --tenant copperline --shipment documents/packet_copper --out out --engine deterministic

scenario:
	$(PYTHON) run_scenario.py reference/corrections_scenario.json --out out/scenario --engine deterministic

eval: demo
	$(PYTHON) evaluate.py --pred out --golden golden

ui:
	$(PYTHON) ui.py

check: test eval
