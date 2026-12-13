"""CLI: seed / health / reindex-memory / chat (минимальный клиент).

  python -m app.cli seed [--file data/knowledge.jsonl]
  python -m app.cli health
  python -m app.cli reindex-memory
  python -m app.cli chat --user alice [--space demo]
  python -m app.cli fault --type lost_write_response_once --count 2 [--space demo]
  python -m app.cli tickets [--space demo]
"""
import argparse
import asyncio
import json
import os
import sys
import uuid

import httpx

APP_URL = os.environ.get("APP_URL", "http://localhost:8080")


async def seed(path: str):
    from qdrant_client import AsyncQdrantClient

    from .db import create_pool
    from .kb import KnowledgeBase
    from .settings import Settings, load_config
    s = Settings.from_env()
    cfg = load_config(s.agent_config)
    pool = await create_pool(s.database_url)
    q = AsyncQdrantClient(url=s.qdrant_url, timeout=10, check_compatibility=False)
    kb = KnowledgeBase(pool, q, s.qdrant_prefix, cfg["index"])
    print("kb seed:", json.dumps(await kb.ingest_file(path), ensure_ascii=False))
    await q.close()
    await pool.close()


def health() -> int:
    try:
        r = httpx.get(APP_URL + "/health", timeout=20)
        body = r.json()
    except Exception as e:  # noqa: BLE001
        print(f"приложение: НЕ ОТВЕЧАЕТ ({type(e).__name__})")
        return 1
    print(f"приложение: ok, конфигурация {body['config_version']}")
    for name, c in body["dependencies"].items():
        extra = {k: v for k, v in c.items() if k != "ok"}
        print(f"  {name:15s} {'ok ' if c['ok'] else 'FAIL'} {json.dumps(extra, ensure_ascii=False) if extra else ''}")
    llm = body["llm"]
    print(f"LLM (отдельно, на обязательные проверки не влияет): {'доступна' if llm['ok'] else 'НЕДОСТУПНА'} "
          f"{json.dumps({k: v for k, v in llm.items() if k != 'ok'}, ensure_ascii=False)}")
    return 0 if body["status"] == "ok" else 1


def fault(type_: str, space: str, count: int):
    """Включить управляемый сбой на стенде (нужен ADMIN_TOKEN и ENABLE_TEST_ADMIN=1)."""
    admin = {"X-Admin-Token": os.environ.get("ADMIN_TOKEN", "")}
    if type_ == "stale_vector_memory":
        r = httpx.post(APP_URL + "/admin/faults", headers=admin, json={"space": space, "type": type_, "enabled": count > 0})
    else:
        r = httpx.post(os.environ.get("DOMAIN_URL", "http://localhost:8090") + "/_admin/faults", headers=admin,
                       json={"space": space, "type": type_, "count": count})
    print(r.status_code, r.text)


def tickets(space: str):
    """Новые обращения в доменном сервисе (служебный просмотр для демо)."""
    r = httpx.get(os.environ.get("DOMAIN_URL", "http://localhost:8090") + "/_admin/tickets", params={"space": space},
                  headers={"X-Admin-Token": os.environ.get("ADMIN_TOKEN", "")})
    rows = r.json().get("tickets", [])
    print(f"новых обращений в пространстве {space}: {len(rows)}")
    for t in rows:
        print(f"  {t['ticket_id']} {t['user_id']}/{t['tenant_id']} {t['service_id']} {t['priority']} {t['status']} | {t['subject']}")


def iter_sse(resp):
    event = None
    for line in resp.iter_lines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:") and event:
            yield event, json.loads(line[5:])
            event = None


def chat(user: str, space: str | None):
    token = os.environ.get("TOKEN_" + user.upper())
    if not token:
        sys.exit(f"нет переменной окружения TOKEN_{user.upper()}")
    headers = {"Authorization": f"Bearer {token}", **({"X-Test-Space": space} if space else {})}
    http = httpx.Client(base_url=APP_URL, headers=headers, timeout=120)
    cid = http.post("/v1/conversations").json()["conversation_id"]
    last_proposal = None
    print(f"диалог {cid}. Команды: /new /memory /remember <ключ> <текст> /forget <ключ> /confirm [proposal_id] /history /quit")
    while True:
        try:
            line = input(f"{user}> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line == "/new":
            cid = http.post("/v1/conversations").json()["conversation_id"]
            print("новый диалог", cid)
        elif line == "/memory":
            print(json.dumps(http.get("/v1/memory").json(), ensure_ascii=False, indent=1))
        elif line == "/history":
            for m in http.get(f"/v1/conversations/{cid}/messages").json()["messages"]:
                print(f"  [{m['role']}/{m['request_state']}] {m['content'][:200]}")
        elif line.startswith("/remember "):
            _, key, value = line.split(" ", 2)
            print(http.put(f"/v1/memory/{key}", json={"value": value}).json())
        elif line.startswith("/forget "):
            print(http.delete(f"/v1/memory/{line.split()[1]}").json())
        elif line.startswith("/confirm"):
            parts = line.split()
            pid = parts[1] if len(parts) > 1 else (last_proposal or {}).get("proposal_id")
            if not pid:
                print("нет предложения для подтверждения")
                continue
            body = {"content_hash": last_proposal["content_hash"]} if last_proposal and last_proposal["proposal_id"] == pid else {}
            # ключ выводится из предложения: повтор команды после сбоя не создаст второе обращение
            r = http.post(f"/v1/proposals/{pid}/confirm", json=body, headers={"Idempotency-Key": f"cli-{pid}"})
            print(r.status_code, json.dumps(r.json(), ensure_ascii=False))
        else:
            try:
                with http.stream("POST", f"/v1/conversations/{cid}/messages", json={"text": line},
                                 headers={"Idempotency-Key": str(uuid.uuid4())}) as r:
                    if r.status_code != 200:
                        print(r.status_code, r.read().decode())
                        continue
                    for event, data in iter_sse(r):
                        if event == "text.delta":
                            print(data["text"], end="", flush=True)
                        elif event == "status":
                            print(f"\033[2m[{data}]\033[0m", file=sys.stderr)
                        elif event == "proposal":
                            last_proposal = data
                            print(f"\n[предложение {data['proposal_id']}: {json.dumps(data['proposal'], ensure_ascii=False)}; подтвердить: /confirm]")
                        elif event.startswith("request.") and event != "request.started":
                            m = data.get("metrics", {})
                            print(f"\n\033[2m[{event} state={data['state']} reason={data['stop_reason']} sources={data.get('sources')} "
                                  f"ttft={m.get('ttft_ms')}ms total={m.get('duration_ms')}ms cost=${m.get('cost_usd')} trace={data.get('trace_id')}]\033[0m")
                            if data.get("error"):
                                print("ошибка:", data["error"]["message"])
            except KeyboardInterrupt:
                print("\n[поток прерван клиентом — сервер отменит запрос]")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("seed")
    p.add_argument("--file", default=os.path.join(os.environ.get("DATA_DIR", "data"), "knowledge.jsonl"))
    sub.add_parser("health")
    sub.add_parser("reindex-memory")
    p = sub.add_parser("fault")
    p.add_argument("--type", required=True, choices=["lost_write_response_once", "http_500_once", "stale_vector_memory"])
    p.add_argument("--space", default="main")
    p.add_argument("--count", type=int, default=1)
    p = sub.add_parser("tickets")
    p.add_argument("--space", default="main")
    p = sub.add_parser("chat")
    p.add_argument("--user", default="alice")
    p.add_argument("--space", default=None)
    a = ap.parse_args()
    if a.cmd == "seed":
        asyncio.run(seed(a.file))
    elif a.cmd == "health":
        sys.exit(health())
    elif a.cmd == "reindex-memory":
        r = httpx.post(APP_URL + "/admin/reindex-memory", headers={"X-Admin-Token": os.environ.get("ADMIN_TOKEN", "")}, timeout=120)
        print(r.status_code, r.text)
    elif a.cmd == "fault":
        fault(a.type, a.space, a.count)
    elif a.cmd == "tickets":
        tickets(a.space)
    elif a.cmd == "chat":
        chat(a.user, a.space)


if __name__ == "__main__":
    main()
