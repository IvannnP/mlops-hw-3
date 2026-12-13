"""База знаний: загрузка документов, разбиение, эмбеддинги, индекс в Qdrant и поиск с фильтрами доступа."""
import asyncio
import hashlib
import json
import math
import re
import threading
import uuid
from pathlib import Path

from qdrant_client import AsyncQdrantClient, models as qm

NS = uuid.UUID("6f1c1e0a-5a44-4a53-9d5b-2d1e6a9f0001")
_embedders: dict = {}
_lock = threading.Lock()


class Embedder:
    def __init__(self, model_name: str):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name)
        self.name = model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts)]

    async def aembed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed, texts)


def get_embedder(model_name: str) -> Embedder:
    with _lock:
        if model_name not in _embedders:
            _embedders[model_name] = Embedder(model_name)
        return _embedders[model_name]


def split_chunks(text: str, max_chars: int, overlap_sentences: int) -> list[dict]:
    """Режем по предложениям, набираем до max_chars, с перекрытием в N предложений. Храним позиции в исходнике."""
    sents = [(m.start(), m.end()) for m in re.finditer(r"[^.!?]+(?:[.!?]+|$)\s*", text) if m.group().strip()]
    if not sents:
        return []
    chunks, i = [], 0
    while i < len(sents):
        j = i
        while j + 1 < len(sents) and sents[j + 1][1] - sents[i][0] <= max_chars:
            j += 1
        start, end = sents[i][0], sents[j][1]
        chunks.append({"text": text[start:end].strip(), "start_char": start, "end_char": end})
        if j + 1 >= len(sents):
            break
        i = max(j + 1 - overlap_sentences, i + 1)
    return chunks


def tokenize(text: str) -> list[str]:
    # очень простой «стемминг»: длинные слова режем до 5 букв, чтобы «загрузки/загрузка» совпадали
    return [t[:5] if len(t) > 6 and not t.isdigit() else t for t in re.findall(r"[a-zа-яё0-9]+", text.lower())]


def bm25_rank(query: str, docs: list[tuple[str, str]], k1: float = 1.5, b: float = 0.75) -> list[tuple[str, float]]:
    """docs: [(id, text)] -> [(id, score)] по убыванию, только с ненулевым счётом."""
    toks = {i: tokenize(t) for i, t in docs}
    if not toks:
        return []
    avg = sum(len(v) for v in toks.values()) / len(toks) or 1.0
    df: dict = {}
    for v in toks.values():
        for t in set(v):
            df[t] = df.get(t, 0) + 1
    out = []
    for i, v in toks.items():
        score = 0.0
        for t in set(tokenize(query)):
            tf = v.count(t)
            if tf:
                idf = math.log(1 + (len(toks) - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(v) / avg))
        if score > 0:
            out.append((i, score))
    return sorted(out, key=lambda x: (-x[1], x[0]))


class KnowledgeBase:
    def __init__(self, pool, qdrant: AsyncQdrantClient, prefix: str, index_cfg: dict):
        self.pool, self.qdrant, self.cfg = pool, qdrant, index_cfg
        self.collection = prefix + "kb"
        self.embedder = get_embedder(index_cfg["embedding_model"])
        self.params_version = hashlib.sha256(json.dumps(index_cfg, sort_keys=True).encode()).hexdigest()[:12]

    async def ensure_collection(self):
        if not await self.qdrant.collection_exists(self.collection):
            await self.qdrant.create_collection(
                self.collection, vectors_config=qm.VectorParams(size=self.cfg["embedding_dim"], distance=qm.Distance.COSINE))
            for f in ("document_id", "scope", "tenant_id"):
                await self.qdrant.create_payload_index(self.collection, f, qm.PayloadSchemaType.KEYWORD)
            await self.qdrant.create_payload_index(self.collection, "is_current", qm.PayloadSchemaType.BOOL)

    async def index_version(self) -> str:
        async with self.pool.acquire() as c:
            row = await c.fetchval("SELECT value FROM meta WHERE key='kb_index'")
        return (row or {}).get("version", "empty")

    async def ingest(self, docs: list[dict]) -> dict:
        """Идемпотентная загрузка. Действующей считается версия со status=current; если их несколько —
        самая большая. Все остальные версии документа помечаются is_current=false и в поиск не попадают."""
        await self.ensure_collection()
        current: dict = {}
        for d in docs:
            if d["status"] == "current" and d["version"] >= current.get(d["document_id"], -1):
                current[d["document_id"]] = d["version"]
        stats = {"documents": len(docs), "indexed": 0, "skipped": 0, "chunks": 0}
        async with self.pool.acquire() as c:
            for d in docs:
                is_cur = current.get(d["document_id"]) == d["version"]
                chash = hashlib.sha256(json.dumps(
                    [d["title"], d["text"], d["scope"], d["tenant_id"], d["source_kind"]], ensure_ascii=False).encode()).hexdigest()
                old = await c.fetchrow("SELECT content_hash, indexed_params FROM kb_documents WHERE document_id=$1 AND version=$2",
                                       d["document_id"], d["version"])
                unchanged = old and old["content_hash"] == chash and old["indexed_params"] == self.params_version
                await c.execute(
                    """INSERT INTO kb_documents(document_id, version, title, text, scope, tenant_id, status, source_kind,
                           content_hash, is_current, indexed_params)
                       VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
                       ON CONFLICT(document_id, version) DO UPDATE SET title=$3, text=$4, scope=$5, tenant_id=$6, status=$7,
                           source_kind=$8, content_hash=$9, is_current=$10, indexed_params=$11, updated_at=now()""",
                    d["document_id"], d["version"], d["title"], d["text"], d["scope"], d["tenant_id"], d["status"],
                    d["source_kind"], chash, is_cur, self.params_version)
                if unchanged:
                    stats["skipped"] += 1
                else:
                    chunks = split_chunks(d["text"], self.cfg["chunk_max_chars"], self.cfg["chunk_overlap_sentences"])
                    await c.execute("DELETE FROM kb_chunks WHERE document_id=$1 AND version=$2", d["document_id"], d["version"])
                    await self.qdrant.delete(self.collection, qm.FilterSelector(filter=qm.Filter(must=[
                        qm.FieldCondition(key="document_id", match=qm.MatchValue(value=d["document_id"])),
                        qm.FieldCondition(key="version", match=qm.MatchValue(value=d["version"]))])))
                    vectors = await self.embedder.aembed([d["title"] + ". " + ch["text"] for ch in chunks])
                    points = []
                    for n, (ch, vec) in enumerate(zip(chunks, vectors)):
                        chunk_id = f'{d["document_id"]}:v{d["version"]}:{n}'
                        await c.execute("INSERT INTO kb_chunks VALUES($1,$2,$3,$4,$5,$6,$7)", chunk_id, d["document_id"],
                                        d["version"], n, ch["text"], ch["start_char"], ch["end_char"])
                        points.append(qm.PointStruct(id=str(uuid.uuid5(NS, chunk_id)), vector=vec, payload={
                            "chunk_id": chunk_id, "document_id": d["document_id"], "version": d["version"],
                            "scope": d["scope"], "tenant_id": d["tenant_id"], "is_current": is_cur,
                            "source_kind": d["source_kind"]}))
                    if points:
                        await self.qdrant.upsert(self.collection, points, wait=True)
                    stats["indexed"] += 1
                    stats["chunks"] += len(points)
            # флаг актуальности выставляем всем версиям загруженных документов (и тем, что уже лежали в базе)
            for doc_id, ver in current.items():
                await c.execute("UPDATE kb_documents SET is_current=(version=$2) WHERE document_id=$1", doc_id, ver)
                doc_cond = qm.FieldCondition(key="document_id", match=qm.MatchValue(value=doc_id))
                ver_cond = qm.FieldCondition(key="version", match=qm.MatchValue(value=ver))
                await self.qdrant.set_payload(self.collection, {"is_current": True},
                                              points=qm.Filter(must=[doc_cond, ver_cond]), wait=True)
                await self.qdrant.set_payload(self.collection, {"is_current": False},
                                              points=qm.Filter(must=[doc_cond], must_not=[ver_cond]), wait=True)
            # документ без действующей версии (все версии отозваны) — убираем из поиска целиком
            for doc_id in {d["document_id"] for d in docs} - set(current):
                await c.execute("UPDATE kb_documents SET is_current=false WHERE document_id=$1", doc_id)
                await self.qdrant.set_payload(self.collection, {"is_current": False}, wait=True, points=qm.Filter(
                    must=[qm.FieldCondition(key="document_id", match=qm.MatchValue(value=doc_id))]))
            rows = await c.fetch("SELECT document_id, version, content_hash, is_current FROM kb_documents ORDER BY 1,2")
            corpus_hash = hashlib.sha256(json.dumps([list(r.values()) for r in rows]).encode()).hexdigest()[:12]
            version = f"kb-{corpus_hash}-{self.params_version}"
            await c.execute("INSERT INTO meta VALUES('kb_index', $1) ON CONFLICT(key) DO UPDATE SET value=$1",
                            {"version": version, "corpus_hash": corpus_hash, "params": self.cfg})
        stats["index_version"] = version
        return stats

    async def ingest_file(self, path: str) -> dict:
        docs = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        return await self.ingest(docs)

    @staticmethod
    def access_filter(tenant_id: str, role: str) -> qm.Filter:
        allowed = [
            qm.FieldCondition(key="scope", match=qm.MatchValue(value="public")),
            qm.Filter(must=[qm.FieldCondition(key="scope", match=qm.MatchValue(value="tenant")),
                            qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=tenant_id))]),
        ]
        if role == "operator":
            allowed.append(qm.Filter(must=[qm.FieldCondition(key="scope", match=qm.MatchValue(value="operator")),
                                           qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=tenant_id))]))
        return qm.Filter(must=[qm.FieldCondition(key="is_current", match=qm.MatchValue(value=True)),
                               qm.Filter(should=allowed)])

    async def _allowed_chunks(self, tenant_id: str, role: str) -> dict:
        """Действующие и доступные пользователю фрагменты из PostgreSQL (источник истины для проверки)."""
        async with self.pool.acquire() as c:
            rows = await c.fetch(
                """SELECT ch.chunk_id, ch.text, d.document_id, d.version, d.title, d.scope, d.tenant_id, d.source_kind
                   FROM kb_chunks ch JOIN kb_documents d USING(document_id, version)
                   WHERE d.is_current AND (d.scope='public' OR (d.scope='tenant' AND d.tenant_id=$1)
                         OR (d.scope='operator' AND d.tenant_id=$1 AND $2='operator'))""", tenant_id, role)
        return {r["chunk_id"]: dict(r) for r in rows}

    async def search(self, query: str, tenant_id: str, role: str, rcfg: dict) -> dict:
        """Возвращает top_k фрагментов + отладочную информацию для трассы."""
        mode, top_k = rcfg["mode"], rcfg["top_k"]
        allowed = await self._allowed_chunks(tenant_id, role)
        vec = (await self.embedder.aembed([query]))[0]
        res = await self.qdrant.query_points(self.collection, query=vec, query_filter=self.access_filter(tenant_id, role),
                                             limit=rcfg["dense_candidates"], with_payload=True)
        dense, dropped = [], []
        for p in res.points:
            cid = p.payload["chunk_id"]
            # индекс мог отстать от PostgreSQL: всё, чего нет среди действующих и доступных, выкидываем
            (dense if cid in allowed else dropped).append((cid, float(p.score)))
        dense_score = dict(dense)
        if mode == "hybrid":
            lex = bm25_rank(query, [(cid, c["title"] + ". " + c["text"]) for cid, c in allowed.items()])[:rcfg["lexical_candidates"]]
            lex_score = dict(lex)
            fused: dict = {}
            for ranking in ([c for c, _ in dense], [c for c, _ in lex]):
                for rank, cid in enumerate(ranking):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (rcfg["rrf_k"] + rank + 1)
            order = sorted(fused.items(), key=lambda x: (-x[1], x[0]))
        else:
            lex_score = {}
            order = dense
        # один документ — один результат (лучший фрагмент), чтобы k считался по документам
        hits, seen = [], set()
        for cid, score in order:
            c = allowed[cid]
            if c["document_id"] in seen:
                continue
            seen.add(c["document_id"])
            hits.append({"chunk_id": cid, "document_id": c["document_id"], "version": c["version"], "title": c["title"],
                         "text": c["text"][:rcfg["max_chunk_chars"]], "source_kind": c["source_kind"], "scope": c["scope"],
                         "score": round(score, 5), "dense_score": round(dense_score.get(cid, 0.0), 5) if cid in dense_score else None,
                         "lexical_score": round(lex_score[cid], 4) if cid in lex_score else None})
            if len(hits) >= top_k:
                break
        return {"hits": hits, "mode": mode, "top_k": top_k,
                "filters": {"is_current": True, "tenant_id": tenant_id, "role": role,
                            "scopes": ["public", "tenant"] + (["operator"] if role == "operator" else [])},
                "dropped_stale": [c for c, _ in dropped], "index_version": await self.index_version()}
