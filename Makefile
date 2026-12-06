PY ?= python3
export PYTHONPATH := src

.PHONY: run test sample docker-run clean
run:            ## end-to-end on sample data (~15 s): demo + benchmark
	$(PY) -m bondengine demo
	$(PY) -m bondengine bench
test:           ## full automated suite (unit, edge-case, invariant, property-based)
	$(PY) -m pytest
sample:         ## regenerate data/sample_bonds.csv deterministically
	$(PY) -c "from datetime import date; from bondengine.sample import write_sample_csv as w; w('data/sample_bonds.csv', 2000, date(2026,12,7))"
docker-run:     ## single command: build the pinned image and run end-to-end
	docker build -t yubi-bond . && docker run --rm yubi-bond
clean:
	rm -rf out .hypothesis .pytest_cache
