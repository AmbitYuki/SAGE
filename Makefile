PYTHON ?= python

.PHONY: test test-all smoke theory docs clean

test:
	$(PYTHON) -m pytest -q -m "not slow"

test-all:
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) scripts/run_pipeline.py --preset tiny --out runs/smoke --steps collect stage1 stage2 calibrate --scenes 4 --iters 100
	$(PYTHON) scripts/evaluate.py --run runs/smoke --methods sage diff_gauss --scenarios S2 --seeds 1

theory:
	$(PYTHON) scripts/verify_theory.py

docs:
	$(PYTHON) scripts/gen_config_docs.py

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache runs
