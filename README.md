# ДЗ 3 — агент поддержки NimbusDesk (RAG + память + инструменты)

Условие: [ASSIGNMENT.md](ASSIGNMENT.md). Отчёт: [reports/REPORT.md](reports/REPORT.md). Сценарий демо: [DEMO.md](DEMO.md).

Что тут есть:

- `app/` — само приложение (FastAPI): диалоги, поток ответа через SSE, цикл агента, память, предложения обращений;
- `domain_service/` — отдельный HTTP-сервис предметной области поверх `data/service_state.json` (тариф, статусы, обращения);
- `app/mock_llm.py` — имитатор модели для тестов и сбоев, без денег;
- `evalkit/` — прогон сценариев, LLM-судья, сравнение версий, нагрузка, экспорт трасс;
- `configs/` — конфигурации `baseline` и `candidate`, общая часть, судья, критерии выпуска;
- `prompts/` — подсказки агента и судьи;
- `tests/` — автотесты (платные вызовы не нужны);
- `results/` — сохранённые результаты оценки, нагрузки и трассы.

## Что нужно

- Docker + Docker Compose v2, `make`. Больше на хосте ничего не ставится.
- Ключ OpenRouter — только для `make eval`, `make load`, `make gate-llm` и живого чата. Для `make test` не нужен.
- Проверял на MacBook (arm64, 8 CPU, Docker с 12 ГБ памяти). Образ ~1.1 ГБ (внутри модель эмбеддингов), первая сборка минут 10.

Модель: `anthropic/claude-haiku-5.5` через OpenRouter. От модели нужно: потоковый ответ, штатный вызов инструментов (tools), контекст от 16k токенов. Можно поставить любую другую с теми же возможностями — в `configs/common.yaml` (`llm.model`). Свой сервер модели тоже подойдёт, если он OpenAI-совместимый: поменять `LLM_BASE_URL` в `.env`.

## Запуск из чистого клона

```bash
cp .env.example .env        # и вписать OPENROUTER_API_KEY (make up сам скопирует, если забыли)
make up                     # собрать и поднять всё
make seed                   # загрузить документы и состояние сервиса
make health                 # проверить
make chat USER_ID=alice     # простой клиент в терминале
```

Трассы смотреть в Jaeger: http://localhost:16686 (сервис `nimbus-agent`). API приложения: http://localhost:8088/docs.

Ключ проверяющего передаётся через окружение (`.env`, переменная `OPENROUTER_API_KEY`). Файл `.env` в git не попадает.

## Команды

| Команда | Что делает |
|---|---|
| `make up` | Собирает образ и поднимает postgres, qdrant, jaeger, domain, mock-llm, app. Данные в томах не трогает |
| `make health` | Приложение + postgres, qdrant, доменный сервис, jaeger. LLM показывается отдельной строкой и на код возврата не влияет |
| `make seed` | Грузит `service_state.json` в доменный сервис и `knowledge.jsonl` в индекс. Можно повторять: дубликатов нет, новые обращения остаются |
| `make test` | Все автотесты на имитаторе LLM. Отдельная база `agent_test` и коллекции `test_*`, рабочие данные не трогает |
| `make gate` | Проверка перед выпуском без секретов: все тесты + отдельно компактный набор (доступ, подтверждение, память, повтор) |
| `make switch CONFIG=candidate` | Переключает активную версию (правит `AGENT_CONFIG` в `.env` и перезапускает только app) |
| `make eval CONFIG=baseline` | Переключает на версию, гоняет 24 eval + 13 своих сценариев по 2 раза на настоящей модели, потом судья. Результат в `results/eval/baseline/` |
| `make compare` | Таблица baseline против candidate → `results/eval/compare.md` |
| `make gate-llm CONFIG=candidate` | Ручной этап с настоящей LLM: компактный набор + критерии из `configs/release_gate.yaml` |
| `make release-check CONFIG=candidate` | Критерии допуска по уже сохранённым итоговым результатам, со сравнением с baseline |
| `make demo` | Живая демонстрация по шагам на настоящей модели, см. [DEMO.md](DEMO.md) |
| `make chat USER_ID=alice SPACE=demo1` | Клиент в терминале. `SPACE` — отдельное пространство данных для демо (по умолчанию `main`) |
| `make fault TYPE=lost_write_response_once COUNT=2 SPACE=demo1` | Включить управляемый сбой на стенде (ещё есть `http_500_once`, `stale_vector_memory`) |
| `make tickets SPACE=demo1` | Показать новые обращения в доменном сервисе |
| `make seed-file FILE=data/demo/demo_note_v2.jsonl` | Загрузить/обновить документы из своего файла |
| `make demo-reset` | Убрать демо-документ из поиска после живого показа (чтобы не мешал оценке) |
| `make trace-demo` | Снять показательные трассы в `results/traces/` |
| `make load CONFIG=baseline CONCURRENCY=4` | Нагрузка: 3 запроса прогрева + 30 на заданном параллелизме → `results/load/` |
| `make traces IDS="<request_id>=имя"` | Экспорт трасс в `results/traces/` |
| `make down` | Останавливает контейнеры, данные остаются |
| `make clean` | Удаляет контейнеры и **тома этого проекта** (`mlops-hw3_*`): диалоги, память, индексы, новые обращения, трассы в Jaeger. Папку `results/` и чужие проекты не трогает. После него нужен снова `make up && make seed` |

## Как устроено (коротко)

```
клиент --SSE--> app (FastAPI) --+--> PostgreSQL: диалоги, сообщения, запросы, память (истина), предложения, журнал инструментов, трассы
                                +--> Qdrant: индекс базы знаний (nimbus_kb) и индекс памяти (nimbus_memory)
                                +--> domain (HTTP): тариф, статусы, обращения — своё хранилище SQLite
                                +--> OpenRouter (LLM) или mock-llm
                                +--> Jaeger (OTLP) — просмотр трасс
```

- Пользователь определяется по токену (`Authorization: Bearer ...`). Токен → пользователь/организация/роль знает только доменный сервис. Модель эти поля не передаёт и поменять не может.
- Тестовые токены лежат в `.env` (`TOKEN_ALICE` и т.д.) — это не секреты, а идентификаторы стенда.
- Заголовок `X-Test-Space` — отдельное пространство для теста/сценария (свои диалоги, память и новые обращения). Работает только при `ENABLE_TEST_ADMIN=1`. Так каждый сценарий оценки стартует с чистого состояния, а общие данные никто не стирает.

### API

| Метод | Путь | Зачем |
|---|---|---|
| POST | `/v1/conversations` | новый диалог |
| POST | `/v1/conversations/{id}/messages` | сообщение, ответ потоком SSE. Заголовок `Idempotency-Key` |
| GET | `/v1/conversations/{id}/messages` | история |
| GET | `/v1/requests/{id}`, POST `/v1/requests/{id}/cancel` | состояние запроса, отмена |
| GET | `/v1/requests/{id}/trace` | трасса запроса (JSON) |
| GET/PUT/DELETE | `/v1/memory`, `/v1/memory/{key}` | память: посмотреть, сохранить/изменить, удалить |
| GET | `/v1/proposals` | предложения обращений |
| POST | `/v1/proposals/{id}/confirm` | подтвердить предложение (обязателен `Idempotency-Key`) |
| GET | `/health` | здоровье |

События SSE: `request.started`, `status` (служебные: память, шаг LLM, инструмент, повтор), `text.delta` (текст ответа), `proposal`, и одно конечное: `request.completed` / `request.failed` / `request.cancelled` / `request.limit`. TTFT считается только по `text.delta`.

### Версии

- `configs/baseline.yaml` и `configs/candidate.yaml` накладываются на `configs/common.yaml`. Версия конфигурации = `имя@хэш` от всего, что влияет на поведение (модель, параметры, текст подсказки, схема инструментов, параметры поиска и индекса). Она пишется в каждый запрос и в трассу.
- Версия индекса = `kb-<хэш корпуса>-<хэш параметров индекса>`, тоже пишется в запрос.
- Точные команды запуска версий: `make switch CONFIG=baseline` / `make switch CONFIG=candidate`.

## Зависимости и образы

Версии образов прибиты в `docker-compose.yml` (postgres 16.6, qdrant v1.12.4, jaeger 1.62.0, python 3.12.8). Python-пакеты прибиты в `requirements.txt` (это `pip freeze` из собранного образа, исходный список — в `requirements.in`).
