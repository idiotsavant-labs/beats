PYTHON ?= python3
OUT_DIR ?= /tmp/beats-demo

.PHONY: help test validate-corpora list-corpora demo install-dev

help:
	@echo "BEATS — Behavioral & Epistemic Analysis Test Suite"
	@echo ""
	@echo "Targets:"
	@echo "  make test              Run full standalone zero-GPU unit & integration test suite"
	@echo "  make validate-corpora  Validate all layered disk corpora (default, domains, models)"
	@echo "  make list-corpora      List available corpus layers, counts, and categories"
	@echo "  make demo              Run instant 3-second zero-GPU demo on bundled Qwen3.5-4B telemetry"
	@echo "  make install-dev       Editable install in active virtualenv"

test:
	CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

validate-corpora:
	CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $(PYTHON) -m beats corpora validate

list-corpora:
	CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $(PYTHON) -m beats corpora list

demo:
	CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $(PYTHON) -m beats run \
		--from-jsonl examples/qwen3.5-4b-cpu/beats_telemetry.jsonl \
		--compare corpora/models/qwen3.5-4b/reference_baseline.json \
		--out-dir $(OUT_DIR) \
		--gate-min-auroc 0.90 \
		--gate-max-brier 0.12 \
		--gate-max-regressions 0
	@echo "Dashboard ready: $(OUT_DIR)/beats_dashboard.html"

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"
