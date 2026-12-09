PY ?= python3
export PYTHONPATH := src

.PHONY: run test sample golden docker-run clean
run:            ## end-to-end on sample data (~20 s): demo + QuantLib validation + demand elasticity + benchmark
	$(PY) -m bondengine demo
	$(PY) -m bondengine validate
	$(PY) -m bondengine demand
	$(PY) -m bondengine bench
test:           ## full automated suite (unit, edge-case, invariant, property-based)
	$(PY) -m pytest
golden:         ## (dev only, needs `pip install -r requirements-dev.txt`) regenerate the QuantLib reference values
	$(PY) scripts/gen_quantlib_golden.py
sample:         ## regenerate data/sample_bonds.csv deterministically
	$(PY) -c "from datetime import date; from bondengine.sample import write_sample_csv as w; w('data/sample_bonds.csv', 2000, date(2026,12,7))"
docker-run:     ## single command: build the pinned image and run end-to-end
	docker build -t yubi-bond . && docker run --rm yubi-bond
clean:
	rm -rf out .hypothesis .pytest_cache
