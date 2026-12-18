PYTHON ?= python3

.PHONY: test lint docs check-docs repro

test:
	$(PYTHON) -B -m unittest discover -s tests -v

lint:
	ruff check servedfloor tests examples/reproduce.py docs/img/make_validation_svg.py scripts/gen_docs.py scripts/eval_sealed.py scripts/prereg_freeze.py

docs:
	$(PYTHON) -B scripts/gen_docs.py

check-docs:
	$(PYTHON) -B scripts/gen_docs.py --check

repro:
	$(PYTHON) -B examples/reproduce.py
	$(PYTHON) -B scripts/gen_docs.py --check
