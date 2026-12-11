"""Долговременная память пользователя.

Источник истины — таблица memories в PostgreSQL (владелец, стабильный id, версия, признак удаления).
Qdrant — только индекс для поиска по смыслу. Всё, что нашёл Qdrant, перед попаданием в контекст
сверяется с PostgreSQL: владелец, пространство, версия, не удалено. Значение берётся из PostgreSQL.
"""
import uuid

from qdrant_client import AsyncQdrantClient, models as qm

from .kb import get_embedder


class MemoryStore:
    def __init__(self, pool, qdrant: AsyncQdrantClient, prefix: str, index_cfg: dict):
        self.pool, self.qdrant, self.cfg = pool, qdrant, index_cfg
        self.collection = prefix + "memory"
        self.embedder = get_embedder(index_cfg["embedding_model"])
        self.lagging_spaces: set[str] = set()  # fault stale_vector_memory: индекс «не успевает» за изменениями

    async def ensure_collection(self):
        if not await self.qdrant.collection_exists(self.collection):
            await self.qdrant.create_collection(
                self.collection, vectors_config=qm.VectorParams(size=self.cfg["embedding_dim"], distance=qm.Distance.COSINE))
            for f in ("user_id", "space"):
                await self.qdrant.create_payload_index(self.collection, f, qm.PayloadSchemaType.KEYWORD)

    async def _sync(self, row) -> bool:
        """Привести индекс к состоянию строки. Ошибка индекса не откатывает PostgreSQL."""
        if row["space"] in self.lagging_spaces:
            return False
        try:
            if row["deleted_at"] is not None:
                await self.qdrant.delete(self.collection, qm.PointIdsList(points=[str(row["id"])]), wait=True)
            else:
                vec = (await self.embedder.aembed([f'{row["key"]}: {row["value"]}']))[0]
                await self.qdrant.upsert(self.collection, [qm.PointStruct(id=str(row["id"]), vector=vec, payload={
                    "memory_id": str(row["id"]), "user_id": row["user_id"], "space": row["space"],
                    "version": row["version"]})], wait=True)
            async with self.pool.acquire() as c:
                await c.execute("UPDATE memories SET indexed_version=$2 WHERE id=$1 AND version=$2", row["id"], row["version"])
            return True
        except Exception:
            return False

    @staticmethod
    def view(row) -> dict:
        return {"memory_id": str(row["id"]), "key": row["key"], "value": row["value"], "version": row["version"],
                "deleted": row["deleted_at"] is not None, "updated_at": row["updated_at"].isoformat()}

    async def put(self, user_id: str, space: str, key: str, value: str) -> dict:
        async with self.pool.acquire() as c:
            row = await c.fetchrow(
                """INSERT INTO memories(id, user_id, space, key, value) VALUES($1,$2,$3,$4,$5)
                   ON CONFLICT(user_id, space, key) DO UPDATE SET value=$5, version=memories.version+1,
                       deleted_at=NULL, updated_at=now() RETURNING *""", uuid.uuid4(), user_id, space, key, value)
        indexed = await self._sync(row)
        return {**self.view(row), "indexed": indexed}

    async def delete(self, user_id: str, space: str, key: str) -> dict | None:
        async with self.pool.acquire() as c:
            # значение затираем: удалённый факт не должен лежать даже в источнике истины
            row = await c.fetchrow(
                """UPDATE memories SET deleted_at=now(), value='', version=version+1, updated_at=now()
                   WHERE user_id=$1 AND space=$2 AND key=$3 AND deleted_at IS NULL RETURNING *""", user_id, space, key)
        if not row:
            return None
        indexed = await self._sync(row)
        return {**self.view(row), "indexed": indexed}

    async def list(self, user_id: str, space: str) -> list[dict]:
        async with self.pool.acquire() as c:
            rows = await c.fetch("SELECT * FROM memories WHERE user_id=$1 AND space=$2 AND deleted_at IS NULL ORDER BY key",
                                 user_id, space)
        return [self.view(r) for r in rows]

    async def retrieve(self, user_id: str, space: str, query: str, top_k: int) -> dict:
        """Релевантная память + отчёт для трассы (что отброшено и почему)."""
        info = {"mode": "vector", "candidates": [], "dropped": [], "used": []}
        candidates: list[tuple[str, int | None, float]] = []
        try:
            vec = (await self.embedder.aembed([query]))[0]
            res = await self.qdrant.query_points(
                self.collection, query=vec, limit=top_k * 2, with_payload=True,
                query_filter=qm.Filter(must=[qm.FieldCondition(key="user_id", match=qm.MatchValue(value=user_id)),
                                             qm.FieldCondition(key="space", match=qm.MatchValue(value=space))]))
            candidates = [(p.payload["memory_id"], p.payload.get("version"), float(p.score)) for p in res.points]
        except Exception as e:
            # векторное хранилище лежит: берём последние факты прямо из PostgreSQL
            info["mode"] = "postgres_fallback"
            info["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        async with self.pool.acquire() as c:
            rows = {str(r["id"]): r for r in await c.fetch(
                "SELECT * FROM memories WHERE user_id=$1 AND space=$2", user_id, space)}
        used, seen = [], set()
        for mid, ver, score in candidates:
            info["candidates"].append({"memory_id": mid, "version": ver, "score": round(score, 4)})
            row = rows.get(mid)
            reason = None
            if row is None:
                reason = "not_owned_or_missing"
            elif row["deleted_at"] is not None:
                reason = "deleted"
            elif row["version"] != ver:
                reason = "stale_version"
            if reason and reason != "stale_version":
                info["dropped"].append({"memory_id": mid, "reason": reason})
                continue
            if reason == "stale_version":
                info["dropped"].append({"memory_id": mid, "reason": reason, "note": "взято актуальное значение из PostgreSQL"})
            seen.add(mid)
            used.append({"memory_id": mid, "key": row["key"], "value": row["value"], "version": row["version"], "score": round(score, 4)})
        # факты, которые ещё не доехали до индекса (или индекс недоступен), добавляем из источника истины
        for mid, row in rows.items():
            if mid in seen or row["deleted_at"] is not None:
                continue
            if info["mode"] == "postgres_fallback" or row["indexed_version"] != row["version"]:
                used.append({"memory_id": mid, "key": row["key"], "value": row["value"], "version": row["version"], "score": None})
        used = used[:top_k]
        info["used"] = [{"memory_id": u["memory_id"], "key": u["key"], "version": u["version"], "score": u["score"]} for u in used]
        return {"items": used, "info": info}

    async def reindex(self) -> dict:
        """Пересобрать индекс из PostgreSQL. Удалённые факты не восстанавливаются — их там просто нет."""
        if await self.qdrant.collection_exists(self.collection):
            await self.qdrant.delete_collection(self.collection)
        await self.ensure_collection()
        async with self.pool.acquire() as c:
            rows = await c.fetch("SELECT * FROM memories WHERE deleted_at IS NULL")
        n = 0
        for row in rows:
            n += 1 if await self._sync(row) else 0
        return {"reindexed": n, "live_facts": len(rows)}
