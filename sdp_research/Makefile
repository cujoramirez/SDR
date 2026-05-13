# =============================================================================
# SDP Research Pipeline — Makefile
#
# Convenience targets for the full reproduction workflow.  Every target
# is idempotent.  Honours the determinism / parallelism env vars
# documented in README.md.
# =============================================================================

PY      ?= python
VENV    ?= .venv
ACTIVATE = source $(VENV)/bin/activate
SHELL   := /bin/bash

.DEFAULT_GOAL := help

.PHONY: help setup-macos venv install data test wp cp stats shap viz \
        all reproducible clean clean-results gpu-mlp gpu-tabpfn cfcp

# ---- bootstrap --------------------------------------------------------------

help:                       ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

setup-macos:                ## One-shot Apple Silicon bootstrap (brew, venv, pip)
	bash scripts/setup_macos.sh

$(VENV)/bin/python:
	python3 -m venv $(VENV)

venv: $(VENV)/bin/python    ## Create venv (CPython, system default)

install: venv               ## pip install -r requirements.txt
	$(ACTIVATE) && $(PY) -m pip install --upgrade pip wheel setuptools && \
	  $(PY) -m pip install -r requirements.txt

# ---- pipeline ---------------------------------------------------------------

data:                       ## Download raw datasets (idempotent)
	$(ACTIVATE) && $(PY) data/download_data.py

test:                       ## Run unit + leakage tests
	$(ACTIVATE) && $(PY) -m pytest tests/ -v

wp:                         ## Within-project experiments (~22-30 min)
	$(ACTIVATE) && $(PY) -m src.experiments_wp

cp:                         ## Cross-project (in-family LOPO) (~8-15 min)
	$(ACTIVATE) && $(PY) -m src.experiments_cp

cfcp:                       ## Cross-FAMILY CP (Jureczko↔AEEEM↔NASA), opt-in
	$(ACTIVATE) && SDP_RUN_CFCP=1 $(PY) -m src.experiments_cp

stats:                      ## Statistical tests (Friedman/Wilcoxon/Cliff)
	$(ACTIVATE) && $(PY) -m src.stats

shap:                       ## SHAP beeswarms + cross-dataset heatmap
	$(ACTIVATE) && $(PY) -m src.shap_analysis

viz:                        ## All publication figures + ranking table
	$(ACTIVATE) && $(PY) -m src.visualizations

all: data test wp cp stats shap viz   ## Full reproduction (~45-60 min)

reproducible: data test                ## Bit-exact reproduction (slow but seeded)
	$(ACTIVATE) && \
	PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
	MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
	SDP_OUTER_N_JOBS=1 SDP_MODEL_THREADS=1 \
	$(PY) -m src.experiments_wp && \
	PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
	MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
	SDP_OUTER_N_JOBS=1 SDP_MODEL_THREADS=1 \
	$(PY) -m src.experiments_cp && \
	$(PY) -m src.stats && $(PY) -m src.visualizations

# ---- GPU / novelty extensions (opt-in) --------------------------------------

gpu-mlp:                    ## Add MPS-backed MLP baseline to wp+cp runs
	$(ACTIVATE) && SDP_ENABLE_MLP=1 $(PY) -m src.experiments_wp && \
	  SDP_ENABLE_MLP=1 $(PY) -m src.experiments_cp

gpu-tabpfn:                 ## Add TabPFN v2 foundation-model baseline
	$(ACTIVATE) && SDP_ENABLE_TABPFN=1 $(PY) -m src.experiments_wp && \
	  SDP_ENABLE_TABPFN=1 $(PY) -m src.experiments_cp

gpu-cfcp:                   ## TabPFN on cross-family CP (combine cfcp + gpu-tabpfn)
	$(ACTIVATE) && SDP_RUN_CFCP=1 SDP_ENABLE_TABPFN=1 $(PY) -m src.experiments_cp

# ---- maintenance ------------------------------------------------------------

clean:                      ## Remove __pycache__ and *.pyc only
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type f -name "*.py[cod]" -delete

clean-results:              ## Remove ALL results (CSVs + figures); keeps raw data
	rm -rf results/tables/*.csv results/figures/*
