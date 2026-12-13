SHELL := /bin/bash
CONFIG ?= baseline
CONCURRENCY ?= 4
RUNS ?= 2
USER_ID ?= alice
SPACE ?= main
COUNT ?= 1
COMPOSE := docker compose
GIT_COMMIT := $(shell git rev-parse --short HEAD 2>/dev/null)
TOOLS := $(COMPOSE) run --rm -T -e GIT_COMMIT=$(GIT_COMMIT) tools

.PHONY: demo-reset fault tickets seed-file trace-demo release-check demo up health seed test gate eval compare load switch down clean chat logs gate-llm traces

.env:
	cp .env.example .env

up: .env ## собрать и запустить, данные в томах сохраняются
	$(COMPOSE) --profile tools build -q tools
	$(COMPOSE) up -d --wait postgres qdrant jaeger domain mock-llm app
	@echo "приложение: http://localhost:$$(grep -E '^APP_PORT=' .env | cut -d= -f2)  трассы (Jaeger): http://localhost:$$(grep -E '^JAEGER_PORT=' .env | cut -d= -f2)"

health: ## приложение + обязательные зависимости, LLM отдельной строкой
	$(COMPOSE) exec -T app python -m app.cli health

seed: ## загрузить выданные данные (можно повторять)
	$(COMPOSE) exec -T domain python -m domain_service.main
	$(COMPOSE) exec -T app python -m app.cli seed

test: .env ## автопроверки без платных вызовов (имитатор LLM, отдельная тестовая БД и коллекции)
	$(COMPOSE) --profile tools build -q tools
	$(COMPOSE) up -d --wait postgres qdrant
	$(TOOLS) pytest -q tests

gate: .env ## проверка перед выпуском без секретов: все тесты + отдельно компактный набор (доступ/подтверждение/память/повтор)
	$(COMPOSE) --profile tools build -q tools
	$(COMPOSE) up -d --wait postgres qdrant
	$(TOOLS) pytest -q tests
	$(TOOLS) pytest -q tests -m gate -rA

switch: .env ## переключить активную версию агента: make switch CONFIG=candidate
	@test -f configs/$(CONFIG).yaml || (echo "нет configs/$(CONFIG).yaml" && exit 1)
	@perl -pi -e 's/^AGENT_CONFIG=.*/AGENT_CONFIG=$(CONFIG)/' .env
	AGENT_CONFIG=$(CONFIG) $(COMPOSE) up -d --wait app
	@$(COMPOSE) exec -T app python -m app.cli health | head -1

eval: switch ## оценка на настоящей модели: make eval CONFIG=baseline [RUNS=2]
	$(TOOLS) python -m evalkit.run_eval --config $(CONFIG) --runs $(RUNS)
	$(TOOLS) python -m evalkit.judge --config $(CONFIG)

compare: ## таблица baseline vs candidate по сохранённым результатам
	$(TOOLS) python -m evalkit.compare

gate-llm: switch ## этап с настоящей LLM (запускается руками, нужен ключ): компактный набор + критерии допуска
	$(TOOLS) python -m evalkit.run_eval --config $(CONFIG) --runs 1 --suite gate --tag gate
	$(TOOLS) python -m evalkit.judge --config $(CONFIG) --tag gate
	$(TOOLS) python -m evalkit.gate --config $(CONFIG) --tag gate

load: switch ## нагрузка: make load CONFIG=baseline CONCURRENCY=4
	$(TOOLS) python -m evalkit.load --config $(CONFIG) --concurrency $(CONCURRENCY)

traces: ## экспорт трасс запросов: make traces IDS="<request_id> ..."
	$(TOOLS) python -m evalkit.export_traces $(IDS)

trace-demo: ## снять показательные трассы в results/traces (4 на настоящей модели + 2 на имитаторе)
	$(TOOLS) python -m evalkit.trace_demo

release-check: ## критерии допуска по итоговым результатам: make release-check CONFIG=candidate
	$(TOOLS) python -m evalkit.gate --config $(CONFIG) --against baseline

demo: ## живая демонстрация по шагам на настоящей модели (ожидаемое и фактическое)
	$(TOOLS) python -m evalkit.demo

chat: ## простой клиент: make chat USER_ID=alice [SPACE=demo]
	$(COMPOSE) run --rm tools python -m app.cli chat --user $(USER_ID) --space $(SPACE)

fault: ## включить сбой на стенде: make fault TYPE=lost_write_response_once COUNT=2 [SPACE=demo]
	$(TOOLS) python -m app.cli fault --type $(TYPE) --count $(COUNT) --space $(SPACE)

tickets: ## показать новые обращения в доменном сервисе: make tickets [SPACE=demo]
	$(TOOLS) python -m app.cli tickets --space $(SPACE)

seed-file: ## загрузить/обновить документы из файла: make seed-file FILE=data/demo/demo_note_v1.jsonl
	$(TOOLS) python -m app.cli seed --file $(FILE)

demo-reset: ## убрать демо-документ из выдачи (обе версии помечаются устаревшими), чтобы он не мешал оценке
	$(TOOLS) python -m app.cli seed --file data/demo/demo_note_off.jsonl

logs:
	$(COMPOSE) logs -f --tail 100 app

down: ## остановить, данные остаются в томах
	$(COMPOSE) down

clean: ## удалить контейнеры и ТОМА этого проекта (диалоги, память, индексы, обращения, трассы в Jaeger). results/ не трогает
	$(COMPOSE) --profile tools down -v --remove-orphans
