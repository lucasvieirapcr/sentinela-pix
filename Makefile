# Atalhos do Sentinela PIX. Requer Docker, make e uv.
# No Windows, o instalador via pip nem sempre coloca o uv no PATH; por isso usamos
# "python -m uv", que funciona nos dois casos. Para trocar: make UV=uv <alvo>

ifeq ($(OS),Windows_NT)
UV ?= python -m uv
else
UV ?= uv
endif
PY = $(UV) run python
CONFIG ?= simulator/config.yaml
RATE ?= 50

.PHONY: help install up down reset simulate generate load stream analyze features train eval model test lint format check

help:
	@echo "install   instala dependências (uv sync)"
	@echo "up        sobe a infraestrutura (Postgres, Redpanda, Redis, Grafana)"
	@echo "down      derruba a infraestrutura (mantém os dados)"
	@echo "reset     derruba e apaga os volumes"
	@echo "simulate  gera o histórico (Parquet) e carrega no Postgres"
	@echo "stream    publica transações em pix.transactions (RATE=50 por segundo)"
	@echo "analyze   gera a análise dos dados simulados em docs/"
	@echo "features  calcula as features históricas (data/features/)"
	@echo "train     treina o LightGBM, escolhe o limiar e registra no MLflow"
	@echo "eval      avalia no teste: docs/fase2_avaliacao.md e evals.results"
	@echo "model     features + train + eval"
	@echo "test      roda os testes"
	@echo "lint      ruff check + verificação de formato"

install:
	$(UV) sync

.env:
	$(PY) -c "import shutil; shutil.copyfile('.env.example', '.env')"

up: .env
	docker compose up -d --wait

down:
	docker compose down

reset:
	docker compose down -v

simulate: generate load

generate:
	$(PY) -m simulator.batch --config $(CONFIG)

load: .env
	$(PY) -m simulator.load

stream: .env
	$(PY) -m simulator.stream --config $(CONFIG) --rate $(RATE)

analyze:
	$(PY) -m simulator.analysis

features:
	$(PY) -m features.historical

train: .env
	$(PY) -m model.train

eval: .env
	$(PY) -m evals.model_report

model: features train eval

test:
	$(UV) run pytest

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

check: lint test
