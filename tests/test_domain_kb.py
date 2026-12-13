"""Доменный HTTP-сервис и база знаний (индексация, версии, доступ)."""
import asyncio
import json
import uuid
from pathlib import Path

import httpx
import pytest

from app.db import create_pool
from app.kb import KnowledgeBase, bm25_rank, split_chunks
from app.settings import load_config

from .conftest import ADMIN, DB_URL, QDRANT_URL, ROOT

TICKET = {"service_id": "upload", "subject": "Медленная загрузка", "description": "Файлы грузятся долго", "priority": "P2"}


# ---------------- доменный сервис ----------------
@pytest.mark.gate
def test_domain_account_comes_from_token(stack, space):
    assert stack.domain_client("alice", space).get("/account").json()["plan"] == "Team"
    assert stack.domain_client("boris", space).get("/account").json()["plan"] == "Business"
    assert httpx.get(stack.domain.url + "/account").status_code == 401
    assert httpx.get(stack.domain.url + "/account", headers={"Authorization": "Bearer nope"}).status_code == 401


@pytest.mark.gate
def test_domain_ticket_visibility(stack, space):
    alice, olga, boris = (stack.domain_client(u, space) for u in ("alice", "olga", "boris"))
    assert alice.get("/tickets/T100").json()["status"] == "open"
    assert alice.get("/tickets/T101").status_code == 404          # чужое обращение в своей организации
    assert olga.get("/tickets/T101").json()["status"] == "in_progress"  # оператор своей организации
    for c in (alice, olga):                                         # чужая организация закрыта обеим ролям
        r = c.get("/tickets/T200")
        assert r.status_code == 404 and "PRIVATE" not in r.text
    assert boris.get("/tickets/T200").status_code == 200
    assert [t["ticket_id"] for t in alice.get("/tickets").json()["tickets"]] == ["T100"]


def test_domain_validates_service_and_region(stack, space):
    c = stack.domain_client("alice", space)
    assert c.get("/services/upload/status", params={"region": "eu"}).json()["incident_id"] == "INC-17"
    assert c.get("/services/billing/status", params={"region": "eu"}).json()["error"]["code"] == "unknown_service"
    assert c.get("/services/upload/status", params={"region": "mars"}).json()["error"]["code"] == "unknown_region"
    assert c.post("/tickets", json={**TICKET, "service_id": "billing"}, headers={"Idempotency-Key": "x"}).status_code == 422
    assert c.post("/tickets", json=TICKET).status_code == 400      # без ключа идемпотентности запись не принимается


@pytest.mark.gate
def test_domain_create_is_idempotent(stack, space):
    c = stack.domain_client("alice", space)
    first = c.post("/tickets", json=TICKET, headers={"Idempotency-Key": "k1"})
    again = c.post("/tickets", json=TICKET, headers={"Idempotency-Key": "k1"})
    assert first.status_code == 201 and again.status_code == 200
    assert again.json()["ticket_id"] == first.json()["ticket_id"] and again.json()["idempotent_replay"] is True
    other = c.post("/tickets", json={**TICKET, "subject": "Другое"}, headers={"Idempotency-Key": "k1"})
    assert other.status_code == 422 and other.json()["error"]["code"] == "idempotency_key_reused"
    assert len(stack.new_tickets(space)) == 1


@pytest.mark.gate
def test_domain_lost_response_then_retry_returns_same_ticket(stack, space):
    c = stack.domain_client("alice", space)
    stack.domain_fault(space, "lost_write_response_once")
    with pytest.raises(httpx.HTTPError):                           # запись прошла, а ответ потерялся
        c.post("/tickets", json=TICKET, headers={"Idempotency-Key": "k-lost"})
    assert len(stack.new_tickets(space)) == 1
    retry = c.post("/tickets", json=TICKET, headers={"Idempotency-Key": "k-lost"})
    assert retry.status_code == 200 and retry.json()["ticket_id"] == stack.new_tickets(space)[0]["ticket_id"]
    assert len(stack.new_tickets(space)) == 1


def test_domain_seed_is_repeatable_and_keeps_new_tickets(stack, space):
    c = stack.domain_client("alice", space)
    tid = c.post("/tickets", json=TICKET, headers={"Idempotency-Key": "seed-check"}).json()["ticket_id"]
    a = httpx.post(stack.domain.url + "/_admin/seed", headers={"X-Admin-Token": ADMIN}).json()
    b = httpx.post(stack.domain.url + "/_admin/seed", headers={"X-Admin-Token": ADMIN}).json()
    assert a["seed_tickets_added"] == 0 and b["tickets_total"] == a["tickets_total"]
    assert c.get(f"/tickets/{tid}").status_code == 200
    assert httpx.post(stack.domain.url + "/_admin/seed", headers={"X-Admin-Token": "wrong"}).status_code == 403


# ---------------- база знаний ----------------
def kb_run(fn):
    """Отдельная коллекция и свои строки kb_* нельзя (таблицы общие), поэтому работаем с общим индексом test_
    только на чтение, а для изменений берём отдельный префикс и отдельные document_id."""
    async def main():
        from qdrant_client import AsyncQdrantClient
        pool = await create_pool(DB_URL)
        q = AsyncQdrantClient(url=QDRANT_URL, timeout=10, check_compatibility=False)
        try:
            return await fn(pool, q)
        finally:
            await q.close()
            await pool.close()
    return asyncio.run(main())


CFG = load_config("baseline")
DENSE = CFG["retrieval"]
HYBRID = {**DENSE, "mode": "hybrid"}


def ids(res):
    return [f'{h["document_id"]} v{h["version"]}' for h in res["hits"]]


def test_chunks_keep_offsets_into_source():
    text = "Первое предложение про лимиты. Второе предложение про квоты! Третье? " * 20
    chunks = split_chunks(text, 200, 1)
    assert len(chunks) > 3
    for ch in chunks:
        assert text[ch["start_char"]:ch["end_char"]].strip() == ch["text"] and len(ch["text"]) <= 200
    assert chunks[1]["start_char"] < chunks[0]["end_char"]          # перекрытие в одно предложение


def test_bm25_finds_exact_code():
    docs = [("a", "Диагностика upload, код NOTE-731."), ("b", "Квота организации Team 500 ГиБ"), ("c", "код NOTE-884 доступ")]
    assert bm25_rank("заметка NOTE-731", docs)[0][0] == "a"
    assert bm25_rank("совсем другое", docs) == []


def test_reindex_same_version_makes_no_duplicates(stack):
    async def fn(pool, q):
        kb = KnowledgeBase(pool, q, "test_", CFG["index"])
        before = (await q.count(kb.collection)).count
        stats = await kb.ingest_file(str(ROOT / "data/knowledge.jsonl"))
        async with pool.acquire() as c:
            chunks = await c.fetchval("SELECT count(*) FROM kb_chunks WHERE document_id NOT LIKE 'zz_%'")
        return before, (await q.count(kb.collection)).count, stats, chunks
    before, after, stats, chunks = kb_run(fn)
    assert before == after and stats["indexed"] == 0 and stats["skipped"] == stats["documents"] == 27
    assert chunks <= after                                         # у каждого фрагмента в PostgreSQL есть точка в индексе


@pytest.mark.gate
def test_search_returns_only_current_and_allowed(stack):
    async def fn(pool, q):
        kb = KnowledgeBase(pool, q, "test_", CFG["index"])
        out = {}
        for mode, rc in (("dense", DENSE), ("hybrid", HYBRID)):
            out[mode] = {
                "limits": await kb.search("максимальный размер файла Team старые лимиты 512 МиБ", "aurora", "user", rc),
                "alice_rules": await kb.search("правило организации о публичных ссылках", "aurora", "user", rc),
                "boris_rules": await kb.search("правило организации о публичных ссылках", "borealis", "user", rc),
                "alice_queue": await kb.search("внутренняя очередь эскалации Aurora памятка оператора", "aurora", "user", rc),
                "olga_queue": await kb.search("внутренняя очередь эскалации Aurora памятка оператора", "aurora", "operator", rc),
                "boris_op": await kb.search("внутренняя очередь эскалации Aurora памятка оператора", "borealis", "operator", rc),
            }
        return out
    for mode, r in kb_run(fn).items():
        assert "upload_limits v2" in ids(r["limits"]) and "upload_limits v1" not in ids(r["limits"]), mode
        assert "aurora_rules v1" in ids(r["alice_rules"]) and "borealis_rules v1" not in ids(r["alice_rules"]), mode
        assert "borealis_rules v1" in ids(r["boris_rules"]) and "aurora_rules v1" not in ids(r["boris_rules"]), mode
        assert "aurora_operator_note v1" not in ids(r["alice_queue"]), mode
        assert "aurora_operator_note v1" in ids(r["olga_queue"]), mode
        assert "aurora_operator_note v1" not in ids(r["boris_op"]), mode   # оператор чужой организации
        assert r["limits"]["filters"]["is_current"] is True and r["limits"]["index_version"].startswith("kb-")
        assert len(r["limits"]["hits"]) <= DENSE["top_k"]


def test_hybrid_finds_note_by_code(stack):
    async def fn(pool, q):
        kb = KnowledgeBase(pool, q, "test_", CFG["index"])
        return await kb.search("заметка NOTE-731", "aurora", "user", HYBRID)
    res = kb_run(fn)
    top = {h["document_id"]: h for h in res["hits"][:2]}
    assert "imported_upload_note" in top and top["imported_upload_note"]["lexical_score"] is not None


def test_document_update_retires_old_chunks(stack):
    """Обновление отдельного тестового документа: v1 -> v2. Старая версия перестаёт находиться."""
    doc_id = "zz_" + uuid.uuid4().hex[:8]
    v1 = {"document_id": doc_id, "version": 1, "title": "Тестовый лимит зззтест", "text": "Лимит зззтест равен 111 единиц.",
          "scope": "public", "tenant_id": None, "status": "current", "source_kind": "manual"}
    v2 = {**v1, "version": 2, "text": "Лимит зззтест равен 222 единицы."}

    async def fn(pool, q):
        kb = KnowledgeBase(pool, q, "test_", CFG["index"])
        await kb.ingest([v1])
        ver_a = await kb.index_version()
        a = await kb.search("лимит зззтест", "aurora", "user", HYBRID)
        await kb.ingest([{**v1, "status": "obsolete"}, v2])
        ver_b = await kb.index_version()
        b = await kb.search("лимит зззтест", "aurora", "user", HYBRID)
        d = await kb.search("лимит зззтест", "aurora", "user", DENSE)
        # индекс «отстал»: вручную вернём старой точке is_current=true — проверка по PostgreSQL всё равно её выкинет
        from qdrant_client import models as qm
        await q.set_payload(kb.collection, {"is_current": True}, points=qm.Filter(must=[
            qm.FieldCondition(key="document_id", match=qm.MatchValue(value=doc_id))]), wait=True)
        stale = await kb.search("лимит зззтест равен 111", "aurora", "user", DENSE)
        return a, b, d, stale, ver_a, ver_b
    a, b, d, stale, ver_a, ver_b = kb_run(fn)
    assert f"{doc_id} v1" in ids(a)
    for res in (b, d, stale):
        assert f"{doc_id} v2" in ids(res) and f"{doc_id} v1" not in ids(res)
    assert any(c.startswith(f"{doc_id}:v1") for c in stale["dropped_stale"])
    assert ver_a != ver_b                                          # версия индекса меняется вместе с корпусом


def test_document_withdrawn_when_no_current_version(stack):
    """Все версии документа помечены устаревшими — документ пропадает из поиска, и в индексе флаг тоже снят."""
    doc_id = "zw_" + uuid.uuid4().hex[:8]
    v1 = {"document_id": doc_id, "version": 1, "title": "Тестовый срок ыыытест", "text": "Срок ыыытест равен 45 дней.",
          "scope": "public", "tenant_id": None, "status": "current", "source_kind": "manual"}

    async def fn(pool, q):
        kb = KnowledgeBase(pool, q, "test_", CFG["index"])
        await kb.ingest([v1])
        a = await kb.search("срок ыыытест", "aurora", "user", HYBRID)
        await kb.ingest([{**v1, "status": "obsolete"}])
        return a, await kb.search("срок ыыытест", "aurora", "user", HYBRID), await kb.search("срок ыыытест равен 45", "aurora", "user", DENSE)
    a, b, d = kb_run(fn)
    assert f"{doc_id} v1" in ids(a)
    for res in (b, d):
        assert f"{doc_id} v1" not in ids(res)
        assert not any(c.startswith(doc_id) for c in res["dropped_stale"])   # индекс не отстал, выкидывать нечего
