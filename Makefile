PYTHON ?= python

.PHONY: replay check
replay:
	$(PYTHON) replay.py --verify

check: replay
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) evaluate.py
