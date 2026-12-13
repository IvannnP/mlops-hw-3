"""Тестовый стенд: настоящие PostgreSQL и Qdrant (отдельная база agent_test и коллекции с префиксом test_),
доменный сервис, имитатор LLM и приложение — все три поднимаются uvicorn-ом в потоках. Платных вызовов нет."""
import asyncio
import json
import os
import socket
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
TOKENS = {"alice": "tok_alice_test", "anton": "tok_anton_test", "olga": "tok_olga_test", "boris": "tok_boris_test"}
ADMIN = "adm_test"
os.environ.update({f"TOKEN_{u.upper()}": t for u, t in TOKENS.items()})
os.environ.update({"ADMIN_TOKEN": ADMIN, "ENABLE_TEST_ADMIN": "1"})

from app.api import create_app  # noqa: E402
from app.db import create_pool, ensure_database  # noqa: E402
from app.kb import KnowledgeBase  # noqa: E402
from app.mock_llm import create_mock_app  # noqa: E402
from app.settings import Settings, load_config  # noqa: E402
from domain_service.main import create_app as create_domain  # noqa: E402

DB_URL = os.environ.get("TEST_DATABASE_URL", "postgresql://agent:agent@postgres:5432/agent_test")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://qdrant:6333")
PREFIX = "test_"
FAST = {"timeouts": {"llm_chunk_gap_s": 2, "llm_call_total_s": 3, "request_deadline_s": 8, "tool_http_s": 2},
        "budgets": {"retry_backoff_s": 0.05}}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, app):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self):
        self.thread.start()
        for _ in range(400):
            if self.server.started:
                return self
            time.sleep(0.05)
        raise RuntimeError("server did not start")

    def stop(self):
        self.server.should_exit = True
        self.thread.join(timeout=10)


def iter_sse(resp):
    event = None
    for line in resp.iter_lines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:") and event:
            yield event, json.loads(line[5:])
            event = None


class Reply:
    def __init__(self, events):
        self.events = events
        self.names = [e for e, _ in events]
        self.text = "".join(d["text"] for e, d in events if e == "text.delta")
        self.final_event, self.final = events[-1]
        self.request_id = self.final.get("request_id")
        self.tools = [(t["tool"], t["error_code"]) for t in self.final.get("tools", [])]


class Stack:
    def __init__(self, tmp):
        self.domain = Server(create_domain(db_path=str(Path(tmp) / "domain.sqlite"))).start()
        self.mock = Server(create_mock_app()).start()
        self.app = None
        self.start_app()

    def settings(self, config="baseline", overrides=None, **kw) -> Settings:
        base = dict(database_url=DB_URL, qdrant_url=QDRANT_URL, qdrant_prefix=PREFIX, domain_url=self.domain.url,
                    llm_base_url=self.mock.url + "/v1", llm_api_key="mock-key", agent_config=config, admin_token=ADMIN,
                    enable_test_admin=True, config_overrides={**FAST, **(overrides or {})})
        return Settings(**{**base, **kw})

    def start_app(self, config="baseline"):
        self.app = Server(create_app(self.settings(config))).start()

    def restart_app(self, config="baseline"):
        self.app.stop()
        self.start_app(config)

    @contextmanager
    def extra_app(self, config="baseline", overrides=None, **kw):
        srv = Server(create_app(self.settings(config, overrides, **kw))).start()
        try:
            yield srv.url
        finally:
            srv.stop()

    def client(self, user: str, space: str, base_url: str | None = None) -> httpx.Client:
        return httpx.Client(base_url=base_url or self.app.url, timeout=30,
                            headers={"Authorization": f"Bearer {TOKENS[user]}", "X-Test-Space": space})

    def domain_client(self, user: str, space: str) -> httpx.Client:
        return httpx.Client(base_url=self.domain.url, timeout=10,
                            headers={"Authorization": f"Bearer {TOKENS[user]}", "X-Test-Space": space})

    # --- имитатор LLM ---
    def script(self, steps, default_delay=None):
        body = {"steps": steps, **({"default_delay": default_delay} if default_delay is not None else {})}
        httpx.post(self.mock.url + "/_control/script", json=body).raise_for_status()

    def llm_requests(self) -> list:
        return httpx.get(self.mock.url + "/_control/requests").json()["requests"]

    def llm_context_dump(self) -> str:
        return json.dumps(self.llm_requests(), ensure_ascii=False)

    # --- доменный сервис ---
    def new_tickets(self, space: str) -> list:
        return httpx.get(self.domain.url + "/_admin/tickets", params={"space": space}, headers={"X-Admin-Token": ADMIN}).json()["tickets"]

    def domain_fault(self, space: str, type_: str, count: int = 1):
        httpx.post(self.domain.url + "/_admin/faults", json={"space": space, "type": type_, "count": count},
                   headers={"X-Admin-Token": ADMIN}).raise_for_status()

    def app_admin(self, method, path, **kw):
        return httpx.request(method, self.app.url + path, headers={"X-Admin-Token": ADMIN}, timeout=60, **kw)


def new_conv(client) -> str:
    r = client.post("/v1/conversations")
    assert r.status_code == 200, r.text
    return r.json()["conversation_id"]


def ask(client, cid, text, key=None):
    """Отправить сообщение и дочитать поток до конца. Возвращает Reply либо httpx.Response при ошибке до потока."""
    with client.stream("POST", f"/v1/conversations/{cid}/messages", json={"text": text},
                       headers={"Idempotency-Key": key} if key else {}) as r:
        if r.status_code != 200:
            r.read()
            return r
        return Reply(list(iter_sse(r)))


def wait_state(client, request_id, states, timeout=8.0):
    t = time.time()
    while time.time() - t < timeout:
        r = client.get(f"/v1/requests/{request_id}").json()
        if r.get("state") in states:
            return r
        time.sleep(0.1)
    raise AssertionError(f"request {request_id} did not reach {states}: {r}")


async def _prepare():
    from qdrant_client import AsyncQdrantClient
    await ensure_database(DB_URL)
    import asyncpg
    conn = await asyncpg.connect(DB_URL)
    await conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
    await conn.close()
    q = AsyncQdrantClient(url=QDRANT_URL, timeout=10, check_compatibility=False)
    for c in (await q.get_collections()).collections:
        if c.name.startswith(PREFIX) or c.name.startswith("tkb"):
            await q.delete_collection(c.name)
    pool = await create_pool(DB_URL)
    kb = KnowledgeBase(pool, q, PREFIX, load_config("baseline")["index"])
    stats = await kb.ingest_file(str(ROOT / "data/knowledge.jsonl"))
    await q.close()
    await pool.close()
    return stats


@pytest.fixture(scope="session")
def stack():
    asyncio.run(_prepare())
    with tempfile.TemporaryDirectory() as tmp:
        s = Stack(tmp)
        state = json.loads((ROOT / "data/service_state.json").read_text(encoding="utf-8"))
        s.domain.server.config.app.state.store.seed(state)
        yield s
        s.app.stop()
        s.mock.stop()
        s.domain.stop()


@pytest.fixture()
def space(stack):
    httpx.post(stack.mock.url + "/_control/reset")
    return "t-" + uuid.uuid4().hex[:12]


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config):
    """Серверы стенда крутятся в фоновых потоках, и при обычном завершении интерпретатора
    процесс изредка падал с кодом 139 уже после итогов (нативные потоки onnxruntime).
    Поэтому выходим сразу, с тем же кодом, что посчитал pytest."""
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(getattr(config, "_exit_code", 0)))


def pytest_sessionfinish(session, exitstatus):
    session.config._exit_code = exitstatus
