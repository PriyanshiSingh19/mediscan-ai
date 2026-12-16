.PHONY: install export dev test lint docker bench compare

install:
	pip install -r requirements-dev.txt

export:            ## PyTorch models -> ONNX (models/), needed before serving
	python scripts/export_onnx.py

dev:
	uvicorn app.main:app --reload --port 8000

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

docker:
	docker compose up --build

bench:             ## end-to-end API latency against a running server
	python scripts/benchmark.py -n 30 -c 2

compare:           ## fidelity + latency: PyTorch vs ONNX FP32 vs ONNX INT8
	python scripts/export_onnx.py --quantize && python scripts/compare_backends.py
