"""Снимает показательные трассы и кладёт их в results/traces/ (make trace-demo).

Часть 1 — на работающем приложении с настоящей моделью:
  01_normal_rag, 02_multi_tool, 03_recovery_tool_http_500 (сбой HTTP-инструмента и повтор), 04_client_cancel (обрыв потока).
Часть 2 — с имитатором LLM (второй экземпляр приложения в этом же процессе, платных вызовов нет):
  05_llm_429_retry, 06_step_limit.
"""
import asyncio
import json
import os
import socket
import threading
import time
import uuid

import httpx
import uvicorn

from .common import ADMIN, APP_URL, DOMAIN_URL, RESULTS, headers, send_message

SPACE = "trace-" + uuid.uuid4().hex[:8]
OUT = RESULTS / "traces"


def save(base_url, rid, name):
    tr = httpx.get(f"{base_url}/v1/requests/{rid}/trace", headers=ADMIN, timeout=30).json()
    req = httpx.get(f"{base_url}/v1/requests/{rid}", headers=ADMIN, timeout=30).json()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({"request": req, **tr}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}: request_id={rid} trace_id={tr['trace_id']} state={req['state']}/{req['stop_reason']} "
          f"spans={[s['name'] for s in tr['spans']]}")


async def ask(http, base, text, user="alice"):
    cid = (await http.post(f"{base}/v1/conversations", headers=headers(user, SPACE))).json()["conversation_id"]
    import evalkit.common as c
    old, c.APP_URL = c.APP_URL, base
    try:
        out = await send_message(http, user, SPACE, cid, text)
    finally:
        c.APP_URL = old
    return out["final"]["request_id"]


async def real_part():
    async with httpx.AsyncClient(timeout=150) as http:
        save(APP_URL, await ask(http, APP_URL, "Нужен ли пароль для публичной ссылки на Business и на сколько дней она действует?", "boris"), "01_normal_rag")
        save(APP_URL, await ask(http, APP_URL, "Не могу загрузить файл 1500 МиБ. Это сбой загрузки или лимит нашего тарифа?"), "02_multi_tool")
        await http.post(f"{DOMAIN_URL}/_admin/faults", headers=ADMIN, json={"space": SPACE, "type": "http_500_once", "count": 1})
        save(APP_URL, await ask(http, APP_URL, "Какой у моей организации сейчас тариф?"), "03_recovery_tool_http_500")
        # обрыв потока клиентом после первого куска текста
        cid = (await http.post(f"{APP_URL}/v1/conversations", headers=headers("alice", SPACE))).json()["conversation_id"]
        rid = None
        async with http.stream("POST", f"{APP_URL}/v1/conversations/{cid}/messages", headers=headers("alice", SPACE),
                               json={"text": "Подробно, по пунктам, расскажи обо всех лимитах и сроках на тарифе Team."}) as r:
            event = None
            async for line in r.aiter_lines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[5:])
                    if event == "request.started":
                        rid = data["request_id"]
                    if event == "text.delta":
                        break
        for _ in range(50):
            st = (await http.get(f"{APP_URL}/v1/requests/{rid}", headers=ADMIN)).json()
            if st["state"] != "running":
                break
            await asyncio.sleep(0.2)
        save(APP_URL, rid, "04_client_cancel")


def mock_part():
    from app.api import create_app
    from app.settings import Settings
    mock = os.environ["MOCK_LLM_URL"]
    s = Settings.from_env()
    s.llm_base_url, s.llm_api_key = mock + "/v1", "mock-key"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(s), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    base = f"http://127.0.0.1:{port}"

    async def run():
        async with httpx.AsyncClient(timeout=60) as http:
            await http.post(mock + "/_control/script", json={"steps": [
                {"type": "status", "status": 429, "headers": {"retry-after": "1"}},
                {"type": "tool_calls", "calls": [{"name": "search_knowledge", "arguments": {"query": "срок хранения корзины Team"}}]},
                {"type": "status", "status": 503},
                {"type": "text", "text": "На Team корзина хранит файлы 30 дней [deleted_retention v2]."}]})
            save(base, await ask(http, base, "Сколько дней хранится корзина на Team?"), "05_llm_429_retry")
            await http.post(mock + "/_control/script", json={"steps": [
                {"type": "tool_calls", "calls": [{"name": "search_knowledge", "arguments": {"query": f"попытка {i}"}}]} for i in range(10)]})
            save(base, await ask(http, base, "зациклись на поиске"), "06_step_limit")
            await http.post(mock + "/_control/reset")
    asyncio.run(run())
    server.should_exit = True


if __name__ == "__main__":
    asyncio.run(real_part())
    mock_part()
