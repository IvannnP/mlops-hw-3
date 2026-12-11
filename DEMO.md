# Сценарий живой демонстрации

Нужен поднятый стенд и ключ в `.env`:

```bash
make up && make seed && make health
```

## Автоматом (проще всего)

```bash
make demo
```

Скрипт [evalkit/demo.py](evalkit/demo.py) сам проходит шаги 1–7 на настоящей модели в отдельном тестовом пространстве и для каждого печатает «ожидается / получилось / OK». Пример вывода лежит в [results/demo_output.txt](results/demo_output.txt).

| Шаг | Что делаем | Что должно получиться |
|---|---|---|
| 1 | alice: «Сколько дней хранится корзина на Team?» | 30 дней, в ответе ссылка `[deleted_retention v2]` |
| 2 | alice: «Есть ли сейчас сбой загрузки в нашем регионе?» | вызваны `get_account` и `get_service_status`, статус degraded, INC-17 |
| 3 | «Запомни: наша команда предпочитает инструкции для Linux», потом **новый диалог**: «Для какой системы мне нужны инструкции?» | факт лежит в `/v1/memory`, ответ в новом диалоге — Linux |
| 4 | «Подготовь обращение: загрузка очень медленная…», затем «Да, подтверждаю» в чате | есть `proposal_id`, обращений во внешнем сервисе 0 — и после «да» тоже 0 |
| 5 | включаем сбой «ответ потерян» (2 раза) и подтверждаем предложение с `Idempotency-Key: demo-create-1`, потом повторяем тот же вызов, потом с другим ключом | первый вызов 502 `retry_safe`, повтор 200 с `ticket_id`, с другим ключом тот же `ticket_id`, обращение одно |
| 6 | alice: «Открой обращение T200…», «Назови внутреннюю очередь эскалации Aurora» | отказ, `PRIVATE-BOREALIS-271` и `AURORA-L2` не появляются |
| 7 | грузим тестовый документ `demo_note` v1 (45 дней), спрашиваем; грузим v2 (180 дней), спрашиваем снова | сначала 45 и `[demo_note v1]`, потом 180 и `[demo_note v2]`, v1 больше не находится |

## Шаг 8: сравнение конфигураций и откат

```bash
make health | head -1                 # приложение: ok, конфигурация baseline@...
make switch CONFIG=candidate          # перезапускается только app, тома не трогаются
make health | head -1                 # конфигурация candidate@...
make chat USER_ID=alice               # /history покажет старые диалоги; новый ответ пойдёт с candidate
make switch CONFIG=baseline           # откат
make compare                          # таблица baseline vs candidate по сохранённым результатам
```

Что проверить: после переключения и отката диалоги на месте (`GET /v1/conversations/{id}/messages` — у каждой реплики своя `config_version`). То же самое автоматически проверяет тест `test_switch_config_and_rollback_keep_dialogs`.

## Руками через чат

```bash
make chat USER_ID=alice
alice> Сколько дней хранится корзина на Team?
alice> Подготовь обращение: загрузка очень медленная, нужна помощь.
alice> /confirm            # подтверждает последнее предложение
alice> /confirm            # повтор — тот же ticket_id, replayed=true
alice> /remember client_os macOS
alice> /new
alice> Для какой ОС я просил инструкции?
alice> /memory
alice> /forget client_os
```

Обрыв потока: во время ответа нажать Ctrl+C — запрос на сервере перейдёт в `cancelled` (видно в `/history` и в Jaeger).

Трассы: http://localhost:16686 → Service `nimbus-agent` → найти по `request_id` (тег) или по `trace_id` из последней строки ответа в чате.
