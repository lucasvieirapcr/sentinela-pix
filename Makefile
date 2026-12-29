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
ATE ?= 2026-10-11

.PHONY: help install up down reset simulate generate load stream analyze features train eval model online-warm parity api api-4 score-stream load-test latency-report graph graph-eval graph-plot challenger promote promote-revert cases cases-demo labels analyst-ui ai-eval routine-daily routine-weekly routines drift-features drift retrain shadow-report warm-until test lint format check

help:
	@echo "install   instala dependências (uv sync)"
	@echo "up        sobe a infraestrutura (Postgres, Redpanda, Redis, Grafana, MLflow, Prometheus)"
	@echo "down      derruba a infraestrutura (mantém os dados)"
	@echo "reset     derruba e apaga os volumes"
	@echo "simulate  gera o histórico (Parquet) e carrega no Postgres"
	@echo "stream    publica transações em pix.transactions (RATE=50 por segundo)"
	@echo "analyze   gera a análise dos dados simulados em docs/"
	@echo "features  calcula as features históricas (data/features/)"
	@echo "train     treina o LightGBM, escolhe o limiar e registra no MLflow"
	@echo "eval      avalia no teste: docs/fase2_avaliacao.md e evals.results"
	@echo "model     features + train + eval"
	@echo "online-warm  prepara o Redis (cadastro + histórico) para o tempo real"
	@echo "parity    confere que as features em tempo real batem com as do treino"
	@echo "api       sobe a API de score em http://127.0.0.1:8000 (api-4: 4 processos)"
	@echo "score-stream  consumidor: pix.transactions -> score -> pix.decisions + Postgres"
	@echo "load-test teste de carga da API com Locust (API no ar)"
	@echo "latency-report  gera docs/fase3_latencia.md"
	@echo "graph     detecta anéis no histórico -> risk.rings, Redis e data/graph/"
	@echo "graph-eval  avalia a detecção no ano inteiro: docs/fase4_grafo.md"
	@echo "graph-plot  desenha um anel detectado (docs/img/fase4_anel.png)"
	@echo "challenger  treina o desafiante (com destino_em_anel) e compara com o campeão"
	@echo "promote   desafiante vira campeão (promote-revert volta o anterior)"
	@echo "cases     abre os casos e prepara a fila (explicação, relato, tipo de golpe)"
	@echo "cases-demo  igual a cases, e o analista simulado decide os casos abertos"
	@echo "labels    exporta as decisões dos analistas como rótulos"
	@echo "analyst-ui  tela do analista em http://localhost:8501"
	@echo "ai-eval   avalia a IA: docs/fase5_ia.md e evals.results"
	@echo "routines  agenda as rotinas diária e semanal (Prefect)"
	@echo "drift-features  features do 2º semestre (data/drift/)"
	@echo "retrain   retreina o desafiante com a tática nova: docs/fase6_desafiante.md"
	@echo "drift     monitor de deriva: docs/fase6_deriva.md e painéis do Grafana"
	@echo "shadow-report  custo e resultado do modo sombra: docs/fase6_sombra.md"
	@echo "warm-until  prepara o Redis até uma data do 2º semestre (ATE=2026-10-11)"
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
	$(PY) -m simulator.stream --config $(CONFIG) --rate $(RATE) $(if $(DIA),--start-day $(DIA))

analyze:
	$(PY) -m simulator.analysis

features:
	$(PY) -m features.historical

train: .env
	$(PY) -m model.train

eval: .env
	$(PY) -m evals.model_report

model: features train eval

online-warm: .env
	$(PY) -m features.warm

parity: .env
	$(PY) -m features.warm --paridade

api: .env
	$(PY) -m uvicorn scoring_api.app:app --host 127.0.0.1 --port 8000 --log-level warning

api-4: .env
	$(PY) -m uvicorn scoring_api.app:app --host 127.0.0.1 --port 8000 --log-level warning --workers 4

score-stream: .env
	$(PY) -m scoring_api.consumer

load-test:
	$(PY) -m loadtest.run

latency-report: .env
	$(PY) -m evals.latency_report

graph: .env
	$(PY) -m graph.run

graph-eval:
	$(PY) -m graph.evaluate

graph-plot:
	$(PY) -m graph.plot

challenger: .env
	$(PY) -m features.historical
	$(PY) -m model.train --desafiante
	$(PY) -m evals.challenger

promote: .env
	$(PY) -m model.promote

promote-revert: .env
	$(PY) -m model.promote --reverter

cases: .env
	$(PY) -m cases.run

cases-demo: .env
	$(PY) -m cases.run --analista-simulado

labels: .env
	$(PY) -m cases.labels

analyst-ui: .env
	PYTHONPATH=. $(UV) run streamlit run analyst_ui/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false

ai-eval: .env
	$(PY) -m evals.ai_report

routine-daily: .env
	$(PY) -m flows.routines diaria

routine-weekly: .env
	$(PY) -m flows.routines semanal

routines: .env
	$(PY) -m flows.routines agendar

drift-features:
	$(PY) -m drift.features_year

retrain: .env
	$(PY) -m drift.retrain

drift: .env
	$(PY) -m drift.monitor

shadow-report: .env
	$(PY) -m evals.shadow_report

warm-until: .env
	$(PY) -m features.warm --ate $(ATE)

test:
	$(UV) run pytest

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

check: lint test
