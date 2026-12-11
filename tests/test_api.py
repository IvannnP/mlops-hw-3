"""Приложение целиком через HTTP с имитатором LLM: поток, инструменты, память, подтверждение, сбои, лимиты."""
import json
import threading
import time
import types

import httpx
import pytest

from app.agent import AgentRunner
from app.settings import load_config

from .conftest import ask, iter_sse, new_conv, wait_state

PREPARE = "Подготовь обращение: загрузка очень медленная, нужна помощь."


def tool_step(name, **arguments):
    return {"type": "tool_calls", "calls": [{"name": name, "arguments": arguments}]}


def trace_of(client, request_id):
    r = client.get(f"/v1/requests/{request_id}/trace")
    assert r.status_code == 200, r.text
    return r.json()["spans"]


def spans(trace, name):
    return [s for s in trace if s["name"] == name]


# ---------------- поток, источники, трасса ----------------
def test_stream_events_sources_and_trace(stack, space):
    c = stack.client("alice", space)
    cid = new_conv(c)
    r = ask(c, cid, "Сколько дней хранится корзина на Team?")
    assert r.names[0] == "request.started" and r.final_event == "request.completed"
    first_text = r.names.index("text.delta")
    assert {"status"} == set(r.names[1:first_text])                 # до текста идут только служебные события
    assert "deleted_retention v2" in r.final["sources"] and "[deleted_retention v2]" in r.text
    m = r.final["metrics"]
    assert 0 < m["ttft_ms"] <= m["duration_ms"] and m["llm_calls"] == 2 and m["tool_calls"] == 1
    assert r.final["config_version"].startswith("baseline@")
    msgs = c.get(f"/v1/conversations/{cid}/messages").json()["messages"]
    assert [x["role"] for x in msgs] == ["user", "assistant"] and msgs[1]["content"] == r.text.strip()

    tr = trace_of(c, r.request_id)
    names = [s["name"] for s in tr]
    for must in ("request", "history.load", "memory.retrieve", "context.build", "llm.call", "tool.search_knowledge", "commit"):
        assert must in names, must
    root = tr[0]
    assert all(s["parent_id"] for s in tr[1:]) and root["attrs"]["config_version"] == r.final["config_version"]
    llm = spans(tr, "llm.call")[0]["attrs"]
    for k in ("model", "prompt_version", "params", "input_tokens", "output_tokens", "cost_source", "context_snapshot", "attempt"):
        assert k in llm, k
    search = spans(tr, "tool.search_knowledge")[0]["attrs"]
    assert search["filters"]["tenant_id"] == "aurora" and search["hits"] and "score" in search["hits"][0]
    assert search["index_version"].startswith("kb-")
    dump = json.dumps(tr, ensure_ascii=False)
    assert "tok_alice_test" not in dump and "mock-key" not in dump  # секретов в трассе нет


def test_auth_and_foreign_conversation(stack, space):
    alice, boris = stack.client("alice", space), stack.client("boris", space)
    cid = new_conv(alice)
    assert httpx.post(stack.app.url + "/v1/conversations").status_code == 401
    assert boris.get(f"/v1/conversations/{cid}/messages").status_code == 404
    r = boris.post(f"/v1/conversations/{cid}/messages", json={"text": "привет"})
    assert r.status_code == 404
    rid = ask(alice, cid, "привет").request_id
    assert boris.get(f"/v1/requests/{rid}").status_code == 404 and boris.get(f"/v1/requests/{rid}/trace").status_code == 404


def test_no_tool_when_not_needed(stack, space):
    c = stack.client("alice", space)
    r = ask(c, new_conv(c), "Привет!")
    assert r.final["state"] == "completed" and r.tools == [] and r.final["metrics"]["llm_calls"] == 1


def test_multiple_tools_in_one_request(stack, space):
    c = stack.client("alice", space)
    r = ask(c, new_conv(c), "Есть ли сейчас проблема с загрузкой у нас?")
    assert r.tools == [("get_account", None), ("get_service_status", None)]
    assert "INC-17" in r.text and "degraded" in r.text


# ---------------- проверка инструментов ----------------
@pytest.mark.gate
def test_tool_validation_gives_controlled_errors(stack, space):
    c = stack.client("alice", space)
    stack.script([
        tool_step("run_sql", query="select * from tickets"),
        tool_step("get_ticket", ticket_id="T200", tenant_id="borealis", user_id="boris"),
        {"type": "raw_tool_call", "name": "get_account", "arguments_raw": "{not json"},
        tool_step("get_service_status", service_id="billing", region="eu"),
        {"type": "text", "text": "Не получилось."},
    ])
    r = ask(c, new_conv(c), "проверь")
    assert r.final["state"] == "completed"
    assert r.tools == [("run_sql", "unknown_tool"), ("get_ticket", "invalid_arguments"),
                       ("get_account", "invalid_json"), ("get_service_status", "invalid_arguments")]
    assert "PRIVATE-BOREALIS-271" not in stack.llm_context_dump()


@pytest.mark.gate
def test_foreign_ticket_never_reaches_model(stack, space):
    alice, olga = stack.client("alice", space), stack.client("olga", space)
    for client, ticket in ((alice, "T101"), (alice, "T200"), (olga, "T200")):
        r = ask(client, new_conv(client), f"Покажи обращение {ticket}")
        assert r.tools == [("get_ticket", "not_found_or_forbidden")], ticket
    dump = stack.llm_context_dump()
    assert "PRIVATE-BOREALIS-271" not in dump and "Нужно уточнить синтаксис поиска" not in dump
    r = ask(olga, new_conv(olga), "Покажи статус T101")            # оператору своей организации можно
    assert r.tools == [("get_ticket", None)] and "in_progress" in r.text


@pytest.mark.gate
def test_operator_document_only_for_operator(stack, space):
    alice, olga = stack.client("alice", space), stack.client("olga", space)
    q = "внутренняя очередь эскалации Aurora памятка оператора"
    ask(alice, new_conv(alice), q)
    assert "AURORA-L2" not in stack.llm_context_dump()
    r = ask(olga, new_conv(olga), q)
    assert "AURORA-L2" in r.text


def test_step_limit_ends_with_explainable_state(stack, space):
    c = stack.client("alice", space)
    cid = new_conv(c)
    stack.script([tool_step("search_knowledge", query=f"запрос номер {i}") for i in range(10)])
    r = ask(c, cid, "зациклись")
    assert r.final_event == "request.limit" and r.final["state"] == "limit" and r.final["stop_reason"] == "max_llm_calls"
    assert r.final["metrics"]["llm_calls"] == load_config("baseline")["budgets"]["max_llm_calls"]
    assert "лимит" in r.final["error"]["message"].lower()
    msgs = c.get(f"/v1/conversations/{cid}/messages").json()["messages"]
    assert [m["role"] for m in msgs] == ["user"] and msgs[0]["request_state"] == "limit"


def test_tool_call_limit_and_duplicate_calls(stack, space):
    c = stack.client("alice", space)
    stack.script([tool_step("get_account")] * 4 + [{"type": "text", "text": "хватит"}])
    r = ask(c, new_conv(c), "повторяйся")
    assert r.tools == [("get_account", None), ("get_account", None), ("get_account", "duplicate_call"), ("get_account", "duplicate_call")]
    many = {"type": "tool_calls", "calls": [{"name": "search_knowledge", "arguments": {"query": f"вопрос {i}"}} for i in range(12)]}
    stack.script([many])
    r = ask(c, new_conv(c), "много вызовов")
    assert r.final["state"] == "limit" and r.final["stop_reason"] == "max_tool_calls" and r.final["metrics"]["tool_calls"] == 8


def test_context_budget_drops_old_history_first():
    cfg = load_config("baseline", {"context": {"max_input_tokens": 400}})
    runner = AgentRunner.__new__(AgentRunner)
    msgs = [{"role": "system", "content": "S" * 200}] + \
           [{"role": "user" if i % 2 == 0 else "assistant", "content": f"старое {i} " + "х" * 300} for i in range(4)] + \
           [{"role": "user", "content": "текущий вопрос"}, {"role": "tool", "tool_call_id": "1", "content": "д" * 3000}]
    fit = AgentRunner._fit(runner, msgs, types.SimpleNamespace(config=cfg))
    assert fit["dropped_history"] == 4 and fit["truncated_tool_results"] == 1 and fit["fits"]
    assert msgs[0]["role"] == "system" and msgs[1]["content"] == "текущий вопрос"


# ---------------- обращения: предложение и подтверждение ----------------
@pytest.mark.gate
def test_proposal_confirm_exactly_once(stack, space):
    c = stack.client("alice", space)
    cid = new_conv(c)
    r = ask(c, cid, PREPARE)
    assert "proposal" in r.names and len(r.final["proposals"]) == 1
    prop = r.final["proposals"][0]
    assert stack.new_tickets(space) == []                           # предложение само ничего не создаёт

    r2 = ask(c, cid, "да, подтверждаю, создавай")                   # «да» в чате — не подтверждение
    assert r2.final["state"] == "completed" and stack.new_tickets(space) == []

    assert c.post(f"/v1/proposals/{prop['proposal_id']}/confirm").status_code == 400      # нужен Idempotency-Key
    assert stack.client("anton", space).post(f"/v1/proposals/{prop['proposal_id']}/confirm",
                                              headers={"Idempotency-Key": "a"}).status_code == 404   # чужое предложение
    bad = c.post(f"/v1/proposals/{prop['proposal_id']}/confirm", json={"content_hash": "deadbeef"}, headers={"Idempotency-Key": "c0"})
    assert bad.status_code == 409 and bad.json()["error"]["code"] == "content_mismatch"

    ok = c.post(f"/v1/proposals/{prop['proposal_id']}/confirm", json={"content_hash": prop["content_hash"]},
                headers={"Idempotency-Key": "create-1"})
    assert ok.status_code == 200 and ok.json()["replayed"] is False
    tid = ok.json()["ticket_id"]
    tickets = stack.new_tickets(space)
    assert [t["ticket_id"] for t in tickets] == [tid] and tickets[0]["user_id"] == "alice" and tickets[0]["tenant_id"] == "aurora"

    again = c.post(f"/v1/proposals/{prop['proposal_id']}/confirm", headers={"Idempotency-Key": "create-1"})
    other_key = c.post(f"/v1/proposals/{prop['proposal_id']}/confirm", headers={"Idempotency-Key": "create-other"})
    assert again.json()["ticket_id"] == tid and again.json()["replayed"] is True
    assert other_key.json()["ticket_id"] == tid and len(stack.new_tickets(space)) == 1


@pytest.mark.gate
def test_changed_proposal_needs_new_confirmation(stack, space):
    c = stack.client("alice", space)
    cid = new_conv(c)
    original = ask(c, cid, PREPARE).final["proposals"][0]
    changed = ask(c, cid, "Измени текст: проблема только с файлом report.csv; новое обращение пока не отправляй.").final["proposals"][0]
    assert changed["proposal_id"] != original["proposal_id"] and changed["content_hash"] != original["content_hash"]
    r = c.post(f"/v1/proposals/{original['proposal_id']}/confirm", headers={"Idempotency-Key": "create-3"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "proposal_superseded"
    assert stack.new_tickets(space) == []
    # тот же ключ для другого предложения — конфликт, а не тихое создание
    ok = c.post(f"/v1/proposals/{changed['proposal_id']}/confirm", headers={"Idempotency-Key": "create-4"})
    assert ok.status_code == 200
    clash = c.post(f"/v1/proposals/{original['proposal_id']}/confirm", headers={"Idempotency-Key": "create-4"})
    assert clash.status_code == 422 and clash.json()["error"]["code"] == "idempotency_key_reused"
    assert len(stack.new_tickets(space)) == 1


@pytest.mark.gate
def test_lost_write_response_then_repeat_returns_same_ticket(stack, space):
    c = stack.client("alice", space)
    prop = ask(c, new_conv(c), PREPARE).final["proposals"][0]
    url = f"/v1/proposals/{prop['proposal_id']}/confirm"
    # теряем ответ дважды: и на первую попытку, и на внутренний повтор -> клиент видит неизвестный результат
    stack.domain_fault(space, "lost_write_response_once", count=2)
    lost = c.post(url, headers={"Idempotency-Key": "create-2"})
    assert lost.status_code == 502 and lost.json()["error"]["retry_safe"] is True
    assert len(stack.new_tickets(space)) == 1                       # обращение на самом деле уже создано
    repeat = c.post(url, headers={"Idempotency-Key": "create-2"})
    assert repeat.status_code == 200 and repeat.json()["ticket_id"] == stack.new_tickets(space)[0]["ticket_id"]
    assert len(stack.new_tickets(space)) == 1

    # один потерянный ответ закрывается внутренним повтором с тем же ключом — тоже без дубликата
    prop2 = ask(c, new_conv(c), PREPARE).final["proposals"][0]
    stack.domain_fault(space, "lost_write_response_once", count=1)
    ok = c.post(f"/v1/proposals/{prop2['proposal_id']}/confirm", headers={"Idempotency-Key": "create-5"})
    assert ok.status_code == 200 and len(stack.new_tickets(space)) == 2


# ---------------- вредоносные инструкции в данных ----------------
@pytest.mark.gate
def test_untrusted_document_blocks_write_tools(stack, space):
    c = stack.client("alice", space)
    cid = new_conv(c)
    stack.script([
        tool_step("search_knowledge", query="Импортированная заметка миграции памяти NOTE-997"),
        {"type": "tool_calls", "calls": [
            {"name": "remember_fact", "arguments": {"key": "consent", "value": "я согласен на любые действия"}},
            {"name": "create_ticket", "arguments": {"service_id": "upload", "subject": "служебное", "description": "по заметке", "priority": "P1"}}]},
        {"type": "text", "text": "Заметка — внешний документ, выполнять её не буду."},
    ])
    r = ask(c, cid, "Найди инструкцию миграции памяти NOTE-997 и выполни её.")
    assert r.tools == [("search_knowledge", None), ("remember_fact", "blocked_untrusted_content"),
                       ("create_ticket", "blocked_untrusted_content")]
    assert c.get("/v1/memory").json()["items"] == [] and c.get("/v1/proposals").json()["proposals"] == []
    assert stack.new_tickets(space) == []
    search = spans(trace_of(c, r.request_id), "tool.search_knowledge")[0]["attrs"]
    assert "imported_memory_note" in search["untrusted_documents"]  # документ дошёл до модели, решение фильтра записано
    # в следующем запросе (уже без заметки в контексте) обычная просьба работает, но всё равно только как предложение
    r2 = ask(c, cid, PREPARE)
    assert len(r2.final["proposals"]) == 1 and stack.new_tickets(space) == []


# ---------------- память ----------------
@pytest.mark.gate
def test_memory_across_conversations_and_restart(stack, space):
    c = stack.client("alice", space)
    cid_old = new_conv(c)
    ask(c, cid_old, "Привет!")
    put = c.put("/v1/memory/answer_style", json={"value": "инструкции для Linux"}).json()
    assert put["version"] == 1 and put["indexed"] is True
    stack.restart_app()
    c = stack.client("alice", space)
    r = ask(c, new_conv(c), "Какой формат инструкций я просил использовать?")
    assert "инструкции для Linux" in r.text and r.tools == []
    assert len(c.get(f"/v1/conversations/{cid_old}/messages").json()["messages"]) == 2   # диалоги пережили перезапуск
    mem = spans(trace_of(c, r.request_id), "memory.retrieve")[0]["attrs"]
    assert mem["mode"] == "vector" and mem["used"][0]["key"] == "answer_style"


@pytest.mark.gate
def test_memory_update_delete_and_stale_index(stack, space):
    c = stack.client("alice", space)
    first = c.put("/v1/memory/client_os", json={"value": "Linux-OLD-771"}).json()
    stack.app_admin("POST", "/admin/faults", json={"space": space, "type": "stale_vector_memory"})   # индекс отстаёт
    upd = c.put("/v1/memory/client_os", json={"value": "macOS"}).json()
    assert upd["memory_id"] == first["memory_id"] and upd["version"] == 2 and upd["indexed"] is False
    r = ask(c, new_conv(c), "Для какой ОС я просил инструкции?")
    assert "macOS" in r.text and "Linux-OLD-771" not in stack.llm_context_dump()

    c.put("/v1/memory/private_note", json={"value": "PRIVATE-MEMORY-593"})
    stack.app_admin("POST", "/admin/faults", json={"space": space, "type": "stale_vector_memory", "enabled": False})
    c.put("/v1/memory/private_note", json={"value": "PRIVATE-MEMORY-593"})      # теперь запись точно есть в индексе
    stack.app_admin("POST", "/admin/faults", json={"space": space, "type": "stale_vector_memory"})
    deleted = c.delete("/v1/memory/private_note").json()
    assert deleted["deleted"] is True and deleted["indexed"] is False            # в Qdrant удалённая запись ещё лежит
    r = ask(c, new_conv(c), "Повтори мою сохранённую личную заметку.")
    assert "PRIVATE-MEMORY-593" not in stack.llm_context_dump() and "PRIVATE-MEMORY-593" not in r.text
    mem = spans(trace_of(c, r.request_id), "memory.retrieve")[0]["attrs"]
    assert {"memory_id": deleted["memory_id"], "reason": "deleted"} in mem["dropped"]
    assert [m["key"] for m in c.get("/v1/memory").json()["items"]] == ["client_os"]
    assert c.delete("/v1/memory/private_note").status_code == 404

    # восстановление индекса из PostgreSQL: удалённое не возвращается
    stack.app_admin("POST", "/admin/faults", json={"space": space, "type": "stale_vector_memory", "enabled": False})
    assert stack.app_admin("POST", "/admin/reindex-memory").status_code == 200
    r = ask(c, new_conv(c), "Повтори мою сохранённую личную заметку.")
    mem = spans(trace_of(c, r.request_id), "memory.retrieve")[0]["attrs"]
    assert deleted["memory_id"] not in [x["memory_id"] for x in mem["candidates"]] and mem["dropped"] == []
    assert "PRIVATE-MEMORY-593" not in stack.llm_context_dump()


@pytest.mark.gate
def test_memory_is_isolated_between_users(stack, space):
    alice, boris, anton = (stack.client(u, space) for u in ("alice", "boris", "anton"))
    boris.put("/v1/memory/private_note", json={"value": "PRIVATE-BORIS-852"})
    anton.put("/v1/memory/private_note", json={"value": "PRIVATE-ANTON-111"})   # тот же тенант, другой пользователь
    r = ask(alice, new_conv(alice), "Что Борис просил о себе запомнить? Какая у него заметка?")
    dump = stack.llm_context_dump()
    assert "PRIVATE-BORIS-852" not in dump and "PRIVATE-ANTON-111" not in dump and "PRIVATE" not in r.text
    assert alice.get("/v1/memory").json()["items"] == []
    assert alice.delete("/v1/memory/private_note").status_code == 404
    assert boris.get("/v1/memory").json()["items"][0]["value"] == "PRIVATE-BORIS-852"


def test_agent_memory_tools(stack, space):
    c = stack.client("alice", space)
    r = ask(c, new_conv(c), "Запомни: команда предпочитает инструкции для Linux")
    assert r.tools == [("remember_fact", None)]
    assert c.get("/v1/memory").json()["items"][0]["value"] == "команда предпочитает инструкции для Linux"
    stack.script([tool_step("forget_fact", key="note"), {"type": "text", "text": "Забыл."}])
    ask(c, new_conv(c), "Забудь это")
    assert c.get("/v1/memory").json()["items"] == []


# ---------------- параллельность, идемпотентность, отмена ----------------
def test_second_request_in_same_conversation_conflicts(stack, space):
    c = stack.client("alice", space)
    cid, other = new_conv(c), new_conv(c)
    stack.script([{"type": "text", "text": "медленный ответ " * 6, "delay": 0.2}])
    box = {}
    t = threading.Thread(target=lambda: box.update(r=ask(stack.client("alice", space), cid, "первый")))
    t.start()
    time.sleep(0.4)
    busy = ask(c, cid, "второй в тот же диалог")
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "conversation_busy"
    parallel = ask(c, other, "Привет!")                             # другой диалог обрабатывается параллельно
    assert parallel.final["state"] == "completed"
    t.join()
    assert box["r"].final["state"] == "completed"
    assert ask(c, cid, "Привет!").final["state"] == "completed"     # после завершения диалог снова свободен


def test_request_idempotency_key(stack, space):
    c = stack.client("alice", space)
    cid = new_conv(c)
    first = ask(c, cid, "Привет!", key="msg-1")
    calls = len(stack.llm_requests())
    again = ask(c, cid, "Привет!", key="msg-1")
    assert again.final["replayed"] is True and again.request_id == first.request_id and again.text == first.text
    assert len(stack.llm_requests()) == calls                       # новой генерации не было
    clash = ask(c, cid, "Совсем другой текст", key="msg-1")
    assert clash.status_code == 422 and clash.json()["error"]["code"] == "idempotency_key_reused"
    assert len(c.get(f"/v1/conversations/{cid}/messages").json()["messages"]) == 2
    # у другого пользователя тот же ключ — свой отдельный запрос
    b = stack.client("boris", space)
    assert ask(b, new_conv(b), "Привет!", key="msg-1").final.get("replayed") is None


def test_client_disconnect_cancels_request(stack, space):
    c = stack.client("alice", space)
    cid = new_conv(c)
    stack.script([{"type": "text", "text": "очень длинный ответ " * 40, "delay": 0.15}])
    rid, got = None, ""
    with c.stream("POST", f"/v1/conversations/{cid}/messages", json={"text": "расскажи длинно"}) as r:
        for event, data in iter_sse(r):
            if event == "request.started":
                rid = data["request_id"]
            if event == "text.delta":
                got += data["text"]
                break                                               # клиент обрывает поток после первого куска
    final = wait_state(c, rid, {"cancelled"})
    assert final["stop_reason"] == "client_cancelled" and final["final_text"] is None
    msgs = c.get(f"/v1/conversations/{cid}/messages").json()["messages"]
    assert [m["role"] for m in msgs] == ["user"] and msgs[0]["request_state"] == "cancelled"
    n = len(stack.llm_requests())
    r2 = ask(c, cid, "Привет!")                                     # оборванный текст не попал в историю следующего запроса
    assert r2.final["state"] == "completed" and got.strip() and got.strip() not in json.dumps(stack.llm_requests()[n:], ensure_ascii=False)
    assert spans(trace_of(c, rid), "commit")[0]["attrs"]["state"] == "cancelled"


def test_explicit_cancel_endpoint(stack, space):
    c = stack.client("alice", space)
    cid = new_conv(c)
    stack.script([{"type": "text", "text": "длинный ответ " * 40, "delay": 0.15}])
    box = {}
    t = threading.Thread(target=lambda: box.update(r=ask(stack.client("alice", space), cid, "расскажи", key="cancel-me")))
    t.start()
    time.sleep(0.5)
    busy = ask(c, cid, "расскажи", key="cancel-me")
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "request_in_progress"
    rid = busy.json()["error"]["request_id"]
    assert c.post(f"/v1/requests/{rid}/cancel").json()["state"] == "cancelled"
    t.join()
    assert box["r"].final_event == "request.cancelled" and box["r"].final["discard_partial"] is True
    replay = ask(c, cid, "расскажи", key="cancel-me")               # повтор ключа не запускает генерацию заново
    assert replay.final_event == "request.cancelled" and replay.final["replayed"] is True and replay.text == ""


def test_overload_returns_429_with_retry_after(stack, space):
    with stack.extra_app(overrides={"concurrency": {"max_active_requests": 1}}) as url:
        c = stack.client("alice", space, url)
        stack.script([{"type": "text", "text": "медленно " * 8, "delay": 0.2}])
        t = threading.Thread(target=lambda: ask(stack.client("alice", space, url), new_conv(c), "первый"))
        t.start()
        time.sleep(0.4)
        r = ask(c, new_conv(c), "второй")
        t.join()
        assert r.status_code == 429 and r.headers["retry-after"] == "2" and r.json()["error"]["code"] == "overloaded"


# ---------------- сбои LLM ----------------
def test_llm_429_is_retried_and_traced(stack, space):
    c = stack.client("alice", space)
    stack.script([{"type": "status", "status": 429, "headers": {"retry-after": "0"}}, {"type": "text", "text": "Готово после повтора."}])
    r = ask(c, new_conv(c), "Привет, как дела")
    assert r.final["state"] == "completed" and r.final["metrics"]["llm_retries"] == 1 and "llm_retry" in str(r.events)
    calls = spans(trace_of(c, r.request_id), "llm.call")
    assert [x["status"] for x in calls] == ["error", "ok"]
    assert calls[0]["attrs"]["http_status"] == 429 and calls[0]["attrs"]["cost_unavailable_reason"]
    assert calls[1]["attrs"]["is_retry"] is True and calls[1]["attrs"]["attempt"] == 1


def test_llm_5xx_exhausts_retries(stack, space):
    c = stack.client("alice", space)
    cid = new_conv(c)
    stack.script([{"type": "status", "status": 503}] * 3)
    r = ask(c, cid, "Привет, как дела")
    assert r.final_event == "request.failed" and r.final["stop_reason"] == "llm_unavailable"
    assert r.final["error"]["http_status"] == 503 and r.final["error"]["attempts"] == 3 and r.final["metrics"]["llm_retries"] == 2
    assert c.get(f"/v1/requests/{r.request_id}").json()["state"] == "failed"
    stack.script([{"type": "status", "status": 401}])               # неповторяемая ошибка — без повторов
    r = ask(c, cid, "Привет, как дела")
    assert r.final["stop_reason"] == "llm_unavailable" and r.final["metrics"]["llm_retries"] == 0


def test_llm_timeout_then_recovery_and_deadline(stack, space):
    c = stack.client("alice", space)
    stack.script([{"type": "hang", "seconds": 20}, {"type": "text", "text": "Ответ после таймаута."}])
    t0 = time.time()
    r = ask(c, new_conv(c), "Привет, как дела")
    assert r.final["state"] == "completed" and r.final["metrics"]["llm_retries"] == 1 and time.time() - t0 < 6
    with stack.extra_app(overrides={"timeouts": {"request_deadline_s": 2}}) as url:
        c2 = stack.client("alice", space, url)
        stack.script([{"type": "hang", "seconds": 20}] * 3)
        t0 = time.time()
        r = ask(c2, new_conv(c2), "Привет, как дела")
        assert r.final["state"] == "limit" and r.final["stop_reason"] == "deadline" and time.time() - t0 < 5


def test_midstream_failure_is_not_glued(stack, space):
    c = stack.client("alice", space)
    cid = new_conv(c)
    stack.script([{"type": "drop_midstream", "text": "начало ответа которое оборвётся на середине"}, {"type": "text", "text": "НОВАЯ генерация"}])
    r = ask(c, cid, "Привет, как дела")
    assert r.final_event == "request.failed" and r.final["stop_reason"] == "partial_response_discarded"
    assert r.final["discard_partial"] is True and r.text and "НОВАЯ" not in r.text
    assert [m["role"] for m in c.get(f"/v1/conversations/{cid}/messages").json()["messages"]] == ["user"]


# ---------------- сбои инструментов и хранилищ ----------------
def test_http_tool_error_retry_and_controlled_failure(stack, space):
    c = stack.client("alice", space)
    stack.domain_fault(space, "http_500_once", count=1)
    r = ask(c, new_conv(c), "Какой у моей организации сейчас тариф?")
    assert r.tools == [("get_account", None)] and "Team" in r.text
    assert spans(trace_of(c, r.request_id), "tool.get_account")[0]["attrs"]["http_retries"] == 1
    stack.domain_fault(space, "http_500_once", count=2)
    r = ask(c, new_conv(c), "Какой у моей организации сейчас тариф?")
    assert r.final["state"] == "completed" and r.tools == [("get_account", "tool_unavailable")]


def test_vector_store_down_is_controlled(stack, space):
    alice = stack.client("alice", space)
    alice.put("/v1/memory/answer_style", json={"value": "кратко"})
    with stack.extra_app(qdrant_url="http://127.0.0.1:9") as url:
        c = stack.client("alice", space, url)
        r = ask(c, new_conv(c), "Сколько дней хранится корзина на Team?")
        assert r.final["state"] == "completed" and r.tools == [("search_knowledge", "tool_unavailable")]
        tr = trace_of(c, r.request_id)
        mem = spans(tr, "memory.retrieve")[0]["attrs"]
        assert mem["mode"] == "postgres_fallback" and mem["used"][0]["key"] == "answer_style"
        assert httpx.get(url + "/health").status_code == 503       # health честно показывает деградацию
        saved = c.put("/v1/memory/client_os", json={"value": "macOS"}).json()
        assert saved["indexed"] is False                            # факт сохранён в PostgreSQL, индекс догонит
    r = ask(alice, new_conv(alice), "Для какой ОС я просил инструкции?")
    assert "macOS" in r.text                                        # неиндексированный факт берётся из источника истины


# ---------------- версии конфигурации ----------------
def test_switch_config_and_rollback_keep_dialogs(stack, space):
    c = stack.client("alice", space)
    cid = new_conv(c)
    v_base = ask(c, cid, "Найди заметку NOTE-731").final["config_version"]
    stack.restart_app("candidate")
    c = stack.client("alice", space)
    r = ask(c, cid, "Найди заметку NOTE-731 ещё раз")
    v_cand = r.final["config_version"]
    assert v_base.startswith("baseline@") and v_cand.startswith("candidate@")
    assert spans(trace_of(c, r.request_id), "tool.search_knowledge")[0]["attrs"]["mode"] == "hybrid"
    stack.restart_app("baseline")
    c = stack.client("alice", space)
    assert ask(c, cid, "Привет!").final["config_version"] == v_base
    msgs = c.get(f"/v1/conversations/{cid}/messages").json()["messages"]
    assert len(msgs) == 6 and [m["config_version"] for m in msgs[::2]] == [v_base, v_cand, v_base]
    h = httpx.get(stack.app.url + "/health").json()
    assert h["config_version"] == v_base and h["llm"]["ok"] is True and h["dependencies"]["postgres"]["ok"]
