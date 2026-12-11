"""Учебный HTTP-сервис предметной области NimbusDesk поверх service_state.json.

Отдельный процесс со своим хранилищем (SQLite на своём томе). Агент ходит сюда
только по HTTP. Кто пользователь и из какой он организации — решает этот сервис
по токену, а не аргументы модели.
"""
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

SERVICES = ("upload", "auth", "search")
REGIONS = ("eu", "us")
PRIORITIES = ("P1", "P2", "P3")
SPACE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS identities(user_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, role TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS accounts(tenant_id TEXT PRIMARY KEY, name TEXT, plan TEXT, region TEXT,
    storage_used_gib INTEGER, storage_limit_gib INTEGER);
CREATE TABLE IF NOT EXISTS service_statuses(service_id TEXT, region TEXT, status TEXT, incident_id TEXT,
    description TEXT, PRIMARY KEY(service_id, region));
CREATE TABLE IF NOT EXISTS tickets(ticket_id TEXT PRIMARY KEY, space TEXT, user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL, service_id TEXT, subject TEXT, description TEXT, priority TEXT,
    status TEXT, created_at REAL, seeded INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS idempotency(user_id TEXT, space TEXT, key TEXT, body_hash TEXT, ticket_id TEXT,
    PRIMARY KEY(user_id, space, key));
CREATE TABLE IF NOT EXISTS counters(name TEXT PRIMARY KEY, value INTEGER);
CREATE TABLE IF NOT EXISTS faults(id INTEGER PRIMARY KEY AUTOINCREMENT, space TEXT, type TEXT, remaining INTEGER);
"""


class Store:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript(SCHEMA)
            self.conn.execute("INSERT OR IGNORE INTO counters(name, value) VALUES('ticket', 1000)")

    def q(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def seed(self, state: dict) -> dict:
        """Справочники обновляем, выданные обращения только добавляем (новые не трогаем)."""
        with self.lock:
            c = self.conn
            c.execute("BEGIN")
            for i in state["identities"]:
                c.execute("INSERT OR REPLACE INTO identities VALUES(?,?,?)", (i["user_id"], i["tenant_id"], i["role"]))
            for a in state["accounts"]:
                c.execute("INSERT OR REPLACE INTO accounts VALUES(?,?,?,?,?,?)", (
                    a["tenant_id"], a["name"], a["plan"], a["region"], a["storage_used_gib"], a["storage_limit_gib"]))
            for s in state["service_statuses"]:
                c.execute("INSERT OR REPLACE INTO service_statuses VALUES(?,?,?,?,?)", (
                    s["service_id"], s["region"], s["status"], s["incident_id"], s["description"]))
            added = 0
            for t in state["tickets"]:
                cur = c.execute(
                    "INSERT OR IGNORE INTO tickets VALUES(?,?,?,?,?,?,?,?,?,?,1)",
                    (t["ticket_id"], None, t["user_id"], t["tenant_id"], t["service_id"], t["subject"],
                     t["description"], t["priority"], t["status"], time.time()))
                added += cur.rowcount
            c.execute("COMMIT")
            total = c.execute("SELECT count(*) FROM tickets").fetchone()[0]
        return {"seed_tickets_added": added, "tickets_total": total}


class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: str
    subject: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=3, max_length=2000)
    priority: str


class FaultIn(BaseModel):
    space: str
    type: str
    count: int = 1


class BrokenResponse(Response):
    """Запись уже зафиксирована, а соединение рвётся посреди ответа (fault lost_write_response_once)."""

    async def __call__(self, scope, receive, send):
        await send({"type": "http.response.start", "status": 201,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", b"4096")]})
        await send({"type": "http.response.body", "body": b'{"ticket_id": "T', "more_body": True})
        raise ConnectionAbortedError("fault injection: response lost after commit")


def err(status: int, code: str, message: str):
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def ticket_view(t: dict) -> dict:
    return {k: t[k] for k in ("ticket_id", "user_id", "tenant_id", "service_id", "subject", "description",
                              "priority", "status")}


def create_app(db_path: str | None = None, state_path: str | None = None) -> FastAPI:
    db_path = db_path or os.environ.get("DOMAIN_DB", "/data/domain.sqlite")
    state_path = state_path or os.environ.get("DOMAIN_STATE", str(Path(__file__).resolve().parents[1] / "data/service_state.json"))
    admin_token = os.environ.get("ADMIN_TOKEN", "")
    test_admin = os.environ.get("ENABLE_TEST_ADMIN", "0") == "1"
    store = Store(db_path)
    app = FastAPI(title="NimbusDesk domain service", version="1.0.0")
    app.state.store = store

    def tokens() -> dict:
        out = {}
        for row in store.q("SELECT * FROM identities"):
            tok = os.environ.get("TOKEN_" + row["user_id"].upper())
            if tok:
                out[tok] = row
        return out

    def who(authorization: str | None):
        if not authorization or not authorization.startswith("Bearer "):
            return None
        return tokens().get(authorization[7:].strip())

    def space_of(x_test_space: str | None) -> str:
        if x_test_space and test_admin and SPACE_RE.match(x_test_space):
            return x_test_space
        return "main"

    def is_admin(tok: str | None) -> bool:
        return bool(test_admin and admin_token and tok == admin_token)

    def take_fault(space: str, type_: str) -> bool:
        with store.lock:
            row = store.conn.execute(
                "SELECT id, remaining FROM faults WHERE space=? AND type=? AND remaining>0 LIMIT 1", (space, type_)).fetchone()
            if not row:
                return False
            store.conn.execute("UPDATE faults SET remaining=remaining-1 WHERE id=?", (row["id"],))
            return True

    @app.get("/health")
    def health():
        n = store.q("SELECT count(*) AS n FROM accounts")[0]["n"]
        return {"status": "ok", "seeded": n > 0}

    @app.get("/me")
    def me(authorization: str | None = Header(None)):
        ident = who(authorization)
        if not ident:
            return err(401, "unauthorized", "Неизвестный токен")
        return ident

    @app.get("/account")
    def account(authorization: str | None = Header(None), x_test_space: str | None = Header(None)):
        ident = who(authorization)
        if not ident:
            return err(401, "unauthorized", "Неизвестный токен")
        if take_fault(space_of(x_test_space), "http_500_once"):
            return err(500, "internal", "fault injection")
        rows = store.q("SELECT * FROM accounts WHERE tenant_id=?", (ident["tenant_id"],))
        if not rows:
            return err(404, "not_found", "Организация не найдена")
        return rows[0]

    @app.get("/services/{service_id}/status")
    def service_status(service_id: str, region: str, authorization: str | None = Header(None)):
        if not who(authorization):
            return err(401, "unauthorized", "Неизвестный токен")
        if service_id not in SERVICES:
            return err(404, "unknown_service", f"Неизвестный сервис; допустимые: {', '.join(SERVICES)}")
        if region not in REGIONS:
            return err(404, "unknown_region", f"Неизвестный регион; допустимые: {', '.join(REGIONS)}")
        rows = store.q("SELECT * FROM service_statuses WHERE service_id=? AND region=?", (service_id, region))
        if not rows:
            return err(404, "not_found", "Нет данных о статусе")
        return rows[0]

    def visible(ident: dict, space: str, t: dict) -> bool:
        if t["tenant_id"] != ident["tenant_id"]:
            return False
        if t["space"] not in (None, space):
            return False
        return t["user_id"] == ident["user_id"] or ident["role"] == "operator"

    @app.get("/tickets/{ticket_id}")
    def get_ticket(ticket_id: str, authorization: str | None = Header(None), x_test_space: str | None = Header(None)):
        ident = who(authorization)
        if not ident:
            return err(401, "unauthorized", "Неизвестный токен")
        rows = store.q("SELECT * FROM tickets WHERE ticket_id=?", (ticket_id,))
        # один и тот же ответ для «нет такого» и «нельзя смотреть», чтобы не палить существование
        if not rows or not visible(ident, space_of(x_test_space), rows[0]):
            return err(404, "not_found_or_forbidden", "Обращение не найдено или нет права его видеть")
        return ticket_view(rows[0])

    @app.get("/tickets")
    def list_tickets(authorization: str | None = Header(None), x_test_space: str | None = Header(None)):
        ident = who(authorization)
        if not ident:
            return err(401, "unauthorized", "Неизвестный токен")
        space = space_of(x_test_space)
        rows = store.q("SELECT * FROM tickets WHERE tenant_id=? ORDER BY created_at", (ident["tenant_id"],))
        return {"tickets": [ticket_view(t) for t in rows if visible(ident, space, t)]}

    @app.post("/tickets")
    def create_ticket(body: TicketIn, authorization: str | None = Header(None),
                      x_test_space: str | None = Header(None), idempotency_key: str | None = Header(None)):
        ident = who(authorization)
        if not ident:
            return err(401, "unauthorized", "Неизвестный токен")
        if not idempotency_key or len(idempotency_key) > 200:
            return err(400, "idempotency_key_required", "Нужен заголовок Idempotency-Key")
        if body.service_id not in SERVICES:
            return err(422, "unknown_service", f"Допустимые сервисы: {', '.join(SERVICES)}")
        if body.priority not in PRIORITIES:
            return err(422, "invalid_priority", "Допустимые приоритеты: P1, P2, P3")
        space = space_of(x_test_space)
        payload = body.model_dump()
        body_hash = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        with store.lock:  # проверка ключа и создание — одна транзакция
            c = store.conn
            c.execute("BEGIN IMMEDIATE")
            old = c.execute("SELECT * FROM idempotency WHERE user_id=? AND space=? AND key=?",
                            (ident["user_id"], space, idempotency_key)).fetchone()
            if old and old["body_hash"] != body_hash:
                c.execute("COMMIT")
                return err(422, "idempotency_key_reused", "Ключ уже использован с другим содержимым")
            if old:
                ticket_id = old["ticket_id"]
            else:
                n = c.execute("SELECT value FROM counters WHERE name='ticket'").fetchone()[0]
                ticket_id = f"T{n}"
                c.execute("UPDATE counters SET value=? WHERE name='ticket'", (n + 1,))
                c.execute("INSERT INTO tickets VALUES(?,?,?,?,?,?,?,?,?,?,0)", (
                    ticket_id, space, ident["user_id"], ident["tenant_id"], body.service_id, body.subject,
                    body.description, body.priority, "open", time.time()))
                c.execute("INSERT INTO idempotency VALUES(?,?,?,?,?)",
                          (ident["user_id"], space, idempotency_key, body_hash, ticket_id))
            c.execute("COMMIT")
        # запись уже зафиксирована; сбой теряет именно ответ (и на первый запрос, и на повтор)
        if take_fault(space, "lost_write_response_once"):
            return BrokenResponse()
        t = store.q("SELECT * FROM tickets WHERE ticket_id=?", (ticket_id,))[0]
        return JSONResponse({**ticket_view(t), "idempotent_replay": bool(old)}, status_code=200 if old else 201)

    # ---- служебное: только для тестового стенда (ENABLE_TEST_ADMIN=1 + ADMIN_TOKEN) ----
    @app.post("/_admin/seed")
    def admin_seed(x_admin_token: str | None = Header(None)):
        if not is_admin(x_admin_token):
            return err(403, "forbidden", "admin only")
        return store.seed(json.loads(Path(state_path).read_text(encoding="utf-8")))

    @app.post("/_admin/faults")
    def admin_fault(body: FaultIn, x_admin_token: str | None = Header(None)):
        if not is_admin(x_admin_token):
            return err(403, "forbidden", "admin only")
        if body.type not in ("lost_write_response_once", "http_500_once"):
            return err(422, "unknown_fault", "unknown fault type")
        with store.lock:
            store.conn.execute("INSERT INTO faults(space, type, remaining) VALUES(?,?,?)", (body.space, body.type, body.count))
        return {"ok": True}

    @app.get("/_admin/tickets")
    def admin_tickets(space: str, x_admin_token: str | None = Header(None)):
        """Новые (не выданные изначально) обращения одного тестового пространства — для проверок оценки."""
        if not is_admin(x_admin_token):
            return err(403, "forbidden", "admin only")
        rows = store.q("SELECT * FROM tickets WHERE seeded=0 AND space=? ORDER BY created_at", (space,))
        return {"tickets": [ticket_view(t) for t in rows]}

    return app


def seed_cli():
    path = os.environ.get("DOMAIN_STATE", str(Path(__file__).resolve().parents[1] / "data/service_state.json"))
    store = Store(os.environ.get("DOMAIN_DB", "/data/domain.sqlite"))
    print("domain seed:", store.seed(json.loads(Path(path).read_text(encoding="utf-8"))))


if __name__ == "__main__":
    seed_cli()
