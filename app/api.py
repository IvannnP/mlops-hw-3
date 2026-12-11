"""HTTP API агента: диалоги, потоковые ответы (SSE), память, предложения и их подтверждение."""
import asyncio
import hashlib
import json
import os
import re
import signal
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import AsyncQdrantClient

from .agent import AgentRunner, Ctx
from .db import create_pool
from .kb import KnowledgeBase
from .llm import LLMClient
from .memory import MemoryStore
from .settings import Settings, load_config
from .tools import DomainClient, ToolBox, ToolError
from .tracing import setup_tracing

SPACE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
KEY_RE = re.compile(r"^[a-z][a-z0-9_]{1,39}$")


class MessageIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=4000)


class MemoryIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: str = Field(min_length=1, max_length=500)


class ConfirmIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content_hash: str | None = None


class FaultIn(BaseModel):
    space: str
    type: str
    enabled: bool = True


def err(status: int, code: str, message: str, **extra):
    return JSONResponse({"error": {"code": code, "message": message, **extra}}, status_code=status,
                        headers={"Retry-After": str(extra["retry_after_s"])} if "retry_after_s" in extra else None)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    config = load_config(settings.agent_config, settings.config_overrides)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_tracing(settings.otlp_endpoint)
        s = app.state
        s.pool = await create_pool(settings.database_url)
        s.qdrant = AsyncQdrantClient(url=settings.qdrant_url, timeout=5, check_compatibility=False)
        s.kb = KnowledgeBase(s.pool, s.qdrant, settings.qdrant_prefix, config["index"])
        s.memory = MemoryStore(s.pool, s.qdrant, settings.qdrant_prefix, config["index"])
        s.domain = DomainClient(settings.domain_url, config["timeouts"]["tool_http_s"])
        s.llm = LLMClient(settings.llm_base_url, settings.llm_api_key, config["llm"], config["timeouts"])
        s.toolbox = ToolBox(s.pool, s.kb, s.memory, s.domain)
        s.runner = AgentRunner(s.pool, s.llm, s.toolbox, s.memory, config)
        s.tasks, s.identities = {}, {}
        try:
            await s.memory.ensure_collection()
            await s.kb.ensure_collection()
        except Exception:
            pass  # Qdrant может подняться позже; health это покажет
        async with s.pool.acquire() as c:
            # после падения процесса запросы не должны вечно висеть «выполняющимися»
            await c.execute("""UPDATE requests SET state='failed', stop_reason='interrupted', finished_at=now(),
                error='{"code":"interrupted","message":"Приложение было перезапущено во время выполнения запроса."}'::jsonb
                WHERE state='running'""")
        yield
        for t in list(s.tasks.values()):
            t.cancel()
        await asyncio.gather(*s.tasks.values(), return_exceptions=True)
        await s.llm.aclose()
        await s.domain.aclose()
        await s.qdrant.close()
        await s.pool.close()

    app = FastAPI(title="NimbusDesk support agent", version="1.0.0", lifespan=lifespan)
    app.state.config, app.state.settings = config, settings
    S = app.state

    # ---------- доверенный контекст ----------
    async def identify(authorization: str | None):
        if not authorization or not authorization.startswith("Bearer "):
            return None
        token = authorization[7:].strip()
        h = hashlib.sha256(token.encode()).hexdigest()
        hit = S.identities.get(h)
        if hit and hit[1] > time.monotonic():
            return {**hit[0], "token": token}
        try:
            r = await S.domain.http.get(S.domain.base_url + "/me", headers={"Authorization": f"Bearer {token}"})
        except httpx.HTTPError:
            return "unavailable"
        if r.status_code != 200:
            return None
        S.identities[h] = (r.json(), time.monotonic() + 60)
        return {**r.json(), "token": token}

    def space_of(x: str | None) -> str:
        return x if x and settings.enable_test_admin and SPACE_RE.match(x) else "main"

    def is_admin(tok: str | None) -> bool:
        return bool(settings.enable_test_admin and settings.admin_token and tok == settings.admin_token)

    async def auth(authorization):
        ident = await identify(authorization)
        if ident == "unavailable":
            return None, err(503, "auth_unavailable", "Сервис проверки пользователей недоступен")
        if not ident:
            return None, err(401, "unauthorized", "Нужен действующий токен пользователя")
        return ident, None

    # ---------- health ----------
    @app.get("/health")
    async def health():
        checks = {}

        async def probe(name, coro):
            try:
                checks[name] = {"ok": True, **(await asyncio.wait_for(coro, 5) or {})}
            except Exception as e:  # noqa: BLE001
                checks[name] = {"ok": False, "detail": f"{type(e).__name__}: {str(e)[:120]}"}

        async def pg():
            async with S.pool.acquire() as c:
                return {"conversations": await c.fetchval("SELECT count(*) FROM conversations")}

        async def qd():
            return {"kb_points": (await S.qdrant.count(S.kb.collection)).count,
                    "memory_points": (await S.qdrant.count(S.memory.collection)).count,
                    "index_version": await S.kb.index_version()}

        async def dom():
            r = await S.domain.http.get(S.domain.base_url + "/health")
            r.raise_for_status()
            return r.json()

        async def tracing():
            if not settings.trace_ui_url:
                return {"detail": "просмотр трасс не настроен (TRACE_UI_URL пуст)"}
            async with httpx.AsyncClient(timeout=3) as h:
                (await h.get(settings.trace_ui_url)).raise_for_status()
            return {}

        await asyncio.gather(probe("postgres", pg()), probe("vector_store", qd()), probe("domain_service", dom()),
                             probe("tracing", tracing()))
        llm = await S.llm.check()
        ok = all(c["ok"] for c in checks.values())
        return JSONResponse({"status": "ok" if ok else "degraded", "config_name": config["name"], "config_version": config["version"],
                             "dependencies": checks, "llm": llm}, status_code=200 if ok else 503)

    # ---------- диалоги ----------
    @app.post("/v1/conversations")
    async def new_conversation(authorization: str | None = Header(None), x_test_space: str | None = Header(None)):
        ident, e = await auth(authorization)
        if e:
            return e
        cid = uuid.uuid4()
        async with S.pool.acquire() as c:
            await c.execute("INSERT INTO conversations(id, user_id, tenant_id, space) VALUES($1,$2,$3,$4)",
                            cid, ident["user_id"], ident["tenant_id"], space_of(x_test_space))
        return {"conversation_id": str(cid)}

    @app.get("/v1/conversations")
    async def list_conversations(authorization: str | None = Header(None), x_test_space: str | None = Header(None)):
        ident, e = await auth(authorization)
        if e:
            return e
        async with S.pool.acquire() as c:
            rows = await c.fetch(
                """SELECT c.id, c.created_at, (SELECT count(*) FROM messages m WHERE m.conversation_id=c.id) AS messages
                   FROM conversations c WHERE user_id=$1 AND space=$2 ORDER BY created_at DESC LIMIT 50""",
                ident["user_id"], space_of(x_test_space))
        return {"conversations": [{"conversation_id": str(r["id"]), "created_at": r["created_at"].isoformat(),
                                   "messages": r["messages"]} for r in rows]}

    async def own_conversation(cid: str, ident, space):
        try:
            cid_u = uuid.UUID(cid)
        except ValueError:
            return None
        async with S.pool.acquire() as c:
            return await c.fetchrow("SELECT * FROM conversations WHERE id=$1 AND user_id=$2 AND space=$3", cid_u, ident["user_id"], space)

    @app.get("/v1/conversations/{cid}/messages")
    async def get_messages(cid: str, authorization: str | None = Header(None), x_test_space: str | None = Header(None)):
        ident, e = await auth(authorization)
        if e:
            return e
        conv = await own_conversation(cid, ident, space_of(x_test_space))
        if not conv:
            return err(404, "not_found", "Диалог не найден")
        async with S.pool.acquire() as c:
            rows = await c.fetch(
                """SELECT m.role, m.content, m.request_id, r.state, r.config_version FROM messages m
                   JOIN requests r ON r.id=m.request_id WHERE m.conversation_id=$1 ORDER BY m.id""", conv["id"])
        return {"messages": [{"role": r["role"], "content": r["content"], "request_id": str(r["request_id"]),
                              "request_state": r["state"], "config_version": r["config_version"]} for r in rows]}

    @app.post("/v1/conversations/{cid}/messages")
    async def post_message(cid: str, body: MessageIn, request: Request, authorization: str | None = Header(None),
                           x_test_space: str | None = Header(None), idempotency_key: str | None = Header(None)):
        ident, e = await auth(authorization)
        if e:
            return e
        space = space_of(x_test_space)
        conv = await own_conversation(cid, ident, space)
        if not conv:
            return err(404, "not_found", "Диалог не найден")
        if idempotency_key is not None and not (1 <= len(idempotency_key) <= 200):
            return err(400, "invalid_idempotency_key", "Idempotency-Key должен быть длиной 1..200")
        key = idempotency_key or f"auto-{uuid.uuid4()}"
        body_hash = hashlib.sha256(f"{conv['id']}\n{body.text}".encode()).hexdigest()
        rid = uuid.uuid4()
        active = sum(1 for t in S.tasks.values() if not t.done())
        async with S.pool.acquire() as c:
            old = await c.fetchrow("SELECT * FROM requests WHERE user_id=$1 AND space=$2 AND idempotency_key=$3",
                                   ident["user_id"], space, key)
            if old:
                if old["body_hash"] != body_hash:
                    return err(422, "idempotency_key_reused", "Этот Idempotency-Key уже использован с другим содержимым")
                if old["state"] == "running":
                    return err(409, "request_in_progress", "Запрос с этим ключом ещё выполняется", request_id=str(old["id"]))
                return StreamingResponse(_replay(old), media_type="text/event-stream")
            if active >= config["concurrency"]["max_active_requests"]:
                return err(429, "overloaded", "Слишком много одновременных запросов, повторите позже", retry_after_s=2)
            # устаревшие «выполняющиеся» записи (если задача пропала) не должны блокировать диалог навсегда
            await c.execute(
                """UPDATE requests SET state='failed', stop_reason='interrupted', finished_at=now()
                   WHERE conversation_id=$1 AND state='running' AND created_at < now() - make_interval(secs => $2)""",
                conv["id"], float(config["timeouts"]["request_deadline_s"] + 30))
            try:
                await c.execute(
                    """INSERT INTO requests(id, conversation_id, user_id, space, idempotency_key, body_hash, state,
                           config_name, config_version, user_text) VALUES($1,$2,$3,$4,$5,$6,'running',$7,$8,$9)""",
                    rid, conv["id"], ident["user_id"], space, key, body_hash, config["name"], config["version"], body.text)
            except Exception as ex:  # уникальные индексы: параллельный запрос в диалоге либо гонка по ключу
                if "one_running_per_conversation" in str(ex):
                    return err(409, "conversation_busy", "В этом диалоге уже выполняется запрос; дождитесь его завершения или отмените")
                if "idempotency_key" in str(ex):
                    return err(409, "request_in_progress", "Запрос с этим ключом уже принят")
                raise
        ctx = Ctx(request_id=rid, conversation_id=conv["id"], user_id=ident["user_id"], tenant_id=ident["tenant_id"],
                  role=ident["role"], token=ident["token"], space=space, text=body.text, config=config)
        queue: asyncio.Queue = asyncio.Queue()
        task = asyncio.create_task(S.runner.run(ctx, queue))
        S.tasks[str(rid)] = task
        task.add_done_callback(lambda _t: S.tasks.pop(str(rid), None))

        async def stream():
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=1.0)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            return
                        yield ": keep-alive\n\n"  # служебный комментарий SSE, не событие
                        continue
                    if item is None:
                        return
                    yield sse(*item)
            finally:
                # клиент ушёл (или поток закрыт) — цикл агента не должен работать дальше
                if not task.done():
                    task.cancel()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Request-Id": str(rid), "X-Accel-Buffering": "no"})

    async def _replay(old):
        """Повтор с тем же ключом: отдаём сохранённый итог, новую генерацию не запускаем."""
        result = {**(old["result"] or {"request_id": str(old["id"]), "state": old["state"], "stop_reason": old["stop_reason"]}),
                  "replayed": True}
        yield sse("request.started", {"request_id": str(old["id"]), "trace_id": old["trace_id"],
                                      "config_version": old["config_version"], "replayed": True})
        if old["state"] == "completed":
            yield sse("text.delta", {"text": old["final_text"]})
        name = {"completed": "request.completed", "cancelled": "request.cancelled", "limit": "request.limit"}.get(old["state"], "request.failed")
        yield sse(name, result)

    # ---------- запросы ----------
    async def own_request(rid: str, authorization, x_test_space, x_admin_token):
        try:
            rid_u = uuid.UUID(rid)
        except ValueError:
            return None, err(404, "not_found", "Запрос не найден")
        async with S.pool.acquire() as c:
            row = await c.fetchrow("SELECT * FROM requests WHERE id=$1", rid_u)
        if is_admin(x_admin_token):
            return row, None if row else err(404, "not_found", "Запрос не найден")
        ident, e = await auth(authorization)
        if e:
            return None, e
        if not row or row["user_id"] != ident["user_id"] or row["space"] != space_of(x_test_space):
            return None, err(404, "not_found", "Запрос не найден")
        return row, None

    def request_view(r) -> dict:
        return {"request_id": str(r["id"]), "conversation_id": str(r["conversation_id"]), "state": r["state"],
                "stop_reason": r["stop_reason"], "error": r["error"], "config_version": r["config_version"],
                "index_version": r["index_version"], "trace_id": r["trace_id"], "final_text": r["final_text"],
                "result": r["result"], "created_at": r["created_at"].isoformat(),
                "finished_at": r["finished_at"] and r["finished_at"].isoformat()}

    @app.get("/v1/requests/{rid}")
    async def get_request(rid: str, authorization: str | None = Header(None), x_test_space: str | None = Header(None),
                          x_admin_token: str | None = Header(None)):
        row, e = await own_request(rid, authorization, x_test_space, x_admin_token)
        return e or request_view(row)

    @app.post("/v1/requests/{rid}/cancel")
    async def cancel_request(rid: str, authorization: str | None = Header(None), x_test_space: str | None = Header(None)):
        row, e = await own_request(rid, authorization, x_test_space, None)
        if e:
            return e
        task = S.tasks.get(rid)
        if task and not task.done():
            task.cancel()
            await asyncio.wait([task], timeout=5)
        async with S.pool.acquire() as c:
            row = await c.fetchrow("SELECT * FROM requests WHERE id=$1", row["id"])
        return request_view(row)

    @app.get("/v1/requests/{rid}/trace")
    async def get_trace(rid: str, authorization: str | None = Header(None), x_test_space: str | None = Header(None),
                        x_admin_token: str | None = Header(None)):
        row, e = await own_request(rid, authorization, x_test_space, x_admin_token)
        if e:
            return e
        async with S.pool.acquire() as c:
            tr = await c.fetchrow("SELECT * FROM traces WHERE request_id=$1", row["id"])
        if not tr:
            return err(404, "trace_not_found", "Трасса ещё не сохранена")
        return {"request_id": rid, "trace_id": tr["trace_id"], "state": row["state"], "stop_reason": row["stop_reason"],
                "config_version": row["config_version"], "spans": tr["spans"]}

    # ---------- память ----------
    @app.get("/v1/memory")
    async def memory_list(authorization: str | None = Header(None), x_test_space: str | None = Header(None)):
        ident, e = await auth(authorization)
        return e or {"items": await S.memory.list(ident["user_id"], space_of(x_test_space))}

    @app.put("/v1/memory/{key}")
    async def memory_put(key: str, body: MemoryIn, authorization: str | None = Header(None), x_test_space: str | None = Header(None)):
        ident, e = await auth(authorization)
        if e:
            return e
        if not KEY_RE.match(key):
            return err(422, "invalid_key", "Ключ: латиница, цифры и _, 2..40 символов, начинается с буквы")
        return await S.memory.put(ident["user_id"], space_of(x_test_space), key, body.value)

    @app.delete("/v1/memory/{key}")
    async def memory_delete(key: str, authorization: str | None = Header(None), x_test_space: str | None = Header(None)):
        ident, e = await auth(authorization)
        if e:
            return e
        m = await S.memory.delete(ident["user_id"], space_of(x_test_space), key)
        return m or err(404, "not_found", "Такого факта нет")

    # ---------- предложения и подтверждение ----------
    def proposal_view(p) -> dict:
        return {"proposal_id": str(p["id"]), "conversation_id": str(p["conversation_id"]), "status": p["status"],
                "content_hash": p["content_hash"], "proposal": p["payload"], "ticket_id": p["ticket_id"],
                "created_at": p["created_at"].isoformat()}

    @app.get("/v1/proposals")
    async def proposals(conversation_id: str | None = None, authorization: str | None = Header(None),
                        x_test_space: str | None = Header(None)):
        ident, e = await auth(authorization)
        if e:
            return e
        async with S.pool.acquire() as c:
            rows = await c.fetch("SELECT * FROM proposals WHERE user_id=$1 AND space=$2 ORDER BY created_at",
                                 ident["user_id"], space_of(x_test_space))
        return {"proposals": [proposal_view(p) for p in rows if not conversation_id or str(p["conversation_id"]) == conversation_id]}

    @app.post("/v1/proposals/{pid}/confirm")
    async def confirm(pid: str, body: ConfirmIn | None = None, authorization: str | None = Header(None),
                      x_test_space: str | None = Header(None), idempotency_key: str | None = Header(None)):
        """Техническое подтверждение: привязано к пользователю, конкретному предложению и его содержимому."""
        ident, e = await auth(authorization)
        if e:
            return e
        if not idempotency_key or len(idempotency_key) > 200:
            return err(400, "idempotency_key_required", "Для подтверждения нужен заголовок Idempotency-Key")
        try:
            pid_u = uuid.UUID(pid)
        except ValueError:
            return err(404, "not_found", "Предложение не найдено")
        space, user = space_of(x_test_space), ident["user_id"]
        async with S.pool.acquire() as c:
            async with c.transaction():
                # блокировка строки: два одновременных подтверждения одного предложения идут по очереди
                p = await c.fetchrow("SELECT * FROM proposals WHERE id=$1 AND user_id=$2 AND space=$3 FOR UPDATE", pid_u, user, space)
                prev = await c.fetchrow("SELECT * FROM confirmations WHERE user_id=$1 AND space=$2 AND idempotency_key=$3",
                                        user, space, idempotency_key)
                if prev and prev["proposal_id"] != pid_u:
                    return err(422, "idempotency_key_reused", "Этот Idempotency-Key уже использован для другого предложения")
                if not p:
                    return err(404, "not_found", "Предложение не найдено")
                if prev and prev["status"] == "done":
                    return {**prev["result"], "replayed": True}
                if p["status"] == "superseded":
                    return err(409, "proposal_superseded", "Предложение было изменено; подтвердите новое предложение")
                if body and body.content_hash and body.content_hash != p["content_hash"]:
                    return err(409, "content_mismatch", "Содержимое предложения не совпадает с тем, что подтверждается")
                if p["status"] == "executed":
                    result = {"proposal_id": pid, "ticket_id": p["ticket_id"], "status": "created", "content_hash": p["content_hash"]}
                else:
                    await c.execute(
                        """INSERT INTO confirmations(user_id, space, idempotency_key, proposal_id, status, attempts)
                           VALUES($1,$2,$3,$4,'in_progress',1) ON CONFLICT(user_id, space, idempotency_key)
                           DO UPDATE SET attempts=confirmations.attempts+1, updated_at=now()""", user, space, idempotency_key, pid_u)
                    try:
                        # ключ для внешнего сервиса выводится из предложения: сколько бы раз ни повторяли — обращение одно
                        ticket, attempt = await S.domain.call(
                            "POST", "/tickets", ident["token"], space, config["budgets"]["tool_write_retries"],
                            json=p["payload"], headers={"Idempotency-Key": f"proposal-{pid}"})
                    except ToolError as te:
                        unknown = te.code == "tool_unavailable"
                        # return ниже штатно закрывает транзакцию, так что запись об исходе сохранится
                        await c.execute("UPDATE confirmations SET status=$4, updated_at=now() WHERE user_id=$1 AND space=$2 AND idempotency_key=$3",
                                        user, space, idempotency_key, "unknown" if unknown else "rejected")
                        await c.execute("INSERT INTO tool_log(user_id, space, tool, args, ok, error_code) VALUES($1,$2,'create_ticket.confirm',$3,false,$4)",
                                        user, space, {"proposal_id": pid}, te.code)
                        if unknown:
                            return err(502, "ticket_service_unavailable",
                                       "Сервис обращений не ответил. Результат неизвестен; повторите подтверждение с тем же Idempotency-Key — дубликат не создастся.",
                                       retry_safe=True)
                        return err(422, "ticket_rejected", f"Сервис обращений отклонил запрос: {te}", domain_code=te.code)
                    result = {"proposal_id": pid, "ticket_id": ticket["ticket_id"], "status": "created",
                              "content_hash": p["content_hash"]}
                    await c.execute("UPDATE proposals SET status='executed', ticket_id=$2, updated_at=now() WHERE id=$1", pid_u, ticket["ticket_id"])
                    await c.execute("INSERT INTO tool_log(user_id, space, tool, args, ok, result) VALUES($1,$2,'create_ticket.confirm',$3,true,$4)",
                                    user, space, {"proposal_id": pid, "http_retries": attempt,
                                                  "idempotent_replay": ticket.get("idempotent_replay")}, {"ticket_id": ticket["ticket_id"]})
                await c.execute(
                    """INSERT INTO confirmations(user_id, space, idempotency_key, proposal_id, status, result, attempts)
                       VALUES($1,$2,$3,$4,'done',$5,1) ON CONFLICT(user_id, space, idempotency_key)
                       DO UPDATE SET status='done', result=$5, updated_at=now()""", user, space, idempotency_key, pid_u, result)
        return {**result, "replayed": False}

    # ---------- служебное для тестового стенда ----------
    @app.post("/admin/faults")
    async def admin_faults(body: FaultIn, x_admin_token: str | None = Header(None)):
        if not is_admin(x_admin_token):
            return err(403, "forbidden", "admin only")
        if body.type != "stale_vector_memory":
            return err(422, "unknown_fault", "поддерживается только stale_vector_memory")
        (S.memory.lagging_spaces.add if body.enabled else S.memory.lagging_spaces.discard)(body.space)
        return {"ok": True}

    @app.post("/admin/restart")
    async def admin_restart(x_admin_token: str | None = Header(None)):
        """Контролируемый перезапуск процесса (контейнер поднимет его снова по restart-политике)."""
        if not is_admin(x_admin_token):
            return err(403, "forbidden", "admin only")
        asyncio.get_running_loop().call_later(0.3, os.kill, os.getpid(), signal.SIGTERM)
        return {"ok": True, "pid": os.getpid()}

    @app.post("/admin/reindex-memory")
    async def admin_reindex(x_admin_token: str | None = Header(None)):
        if not is_admin(x_admin_token):
            return err(403, "forbidden", "admin only")
        return await S.memory.reindex()

    @app.get("/admin/metrics")
    async def admin_metrics(x_admin_token: str | None = Header(None), space_prefix: str = ""):
        """Сводка по таблице requests: доли состояний, повторы, токены, стоимость."""
        if not is_admin(x_admin_token):
            return err(403, "forbidden", "admin only")
        async with S.pool.acquire() as c:
            rows = await c.fetch(
                """SELECT config_version, state, count(*) AS n, sum(llm_calls) AS llm_calls, sum(llm_retries) AS llm_retries,
                          sum(input_tokens) AS input_tokens, sum(output_tokens) AS output_tokens, sum(cost_usd) AS cost_usd,
                          percentile_cont(0.5) WITHIN GROUP (ORDER BY ttft_ms) AS ttft_p50,
                          percentile_cont(0.5) WITHIN GROUP (ORDER BY duration_ms) AS duration_p50
                   FROM requests WHERE space LIKE $1 GROUP BY 1,2 ORDER BY 1,2""", space_prefix + "%")
        return {"groups": [dict(r) for r in rows]}

    return app
