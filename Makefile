PYTHON ?= .venv/bin/python

.PHONY: setup fetch-catalog evaluate benchmark-modes test check-contract clean

setup:
	uv venv --python 3.12
	uv pip install --python $(PYTHON) -e .

fetch-catalog:
	$(PYTHON) scripts/fetch_epa_catalog.py --download --out-dir data

evaluate:
	PYDANTIC_AI_NO_BANNER=1 $(PYTHON) -m vehimatch.cli evaluate

benchmark-modes:
	PYDANTIC_AI_NO_BANNER=1 $(PYTHON) -m vehimatch.cli benchmark-modes --output-dir runs/benchmark

test:
	PYDANTIC_AI_NO_BANNER=1 $(PYTHON) -m unittest discover -s tests -p 'test_*.py' -v

check-contract:
	$(PYTHON) -m vehimatch.governance.fingerprint --verify contracts/vehicle_quote_v2.yaml

clean:
	rm -rf runs build dist *.egg-info
