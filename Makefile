VENV ?= .venv
PYTHON := $(VENV)/bin/python
RUFF := $(VENV)/bin/ruff
TY := $(VENV)/bin/ty
CODE := src analysis experiments scripts tests

.PHONY: check lint format typecheck test reproduce

check: lint typecheck

lint:
	$(RUFF) check $(CODE)
	$(RUFF) format --check $(CODE)

format:
	$(RUFF) format $(CODE)

typecheck:
	$(TY) check --error-on-warning $(CODE)

test:
	CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 $(PYTHON) -m unittest discover -s tests -v

reproduce:
	mkdir -p outputs
	$(PYTHON) analysis/tables/table_1.py
	$(PYTHON) analysis/figures/plot.py --output outputs/figures
	$(PYTHON) experiments/supplementary/analyze.py > outputs/appendix.csv
