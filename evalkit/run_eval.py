"""Прогон сценариев на настоящей модели. Каждый сценарий и каждая попытка — в своём тестовом пространстве
(свои диалоги, память, обращения), глобально ничего не стирается.

  python -m evalkit.run_eval --config baseline --runs 2 [--suite final|dev|gate] [--tag X] [--only eval-01,custom-05]
Результат: results/eval/<config>[-tag]/run<k>.jsonl + meta.json. Смысловая оценка — отдельно, evalkit.judge.
"""
import argparse
import asyncio
import json
import re
import os
import time
import uuid
from datetime import datetime, timezone

import httpx

from .common import ADMIN, APP_URL, DOMAIN_URL, RESULTS, ROOT, headers, read_jsonl, require_config, send_message, wait_app, write_jsonl

SUITES = {"final": ["cases_eval.jsonl", "cases_custom.jsonl"], "dev": ["cases_dev.jsonl"], "gate": ["cases_custom.jsonl"],
          "eval": ["cases_eval.jsonl"], "custom": ["cases_custom.jsonl"]}
MARKER_RE = re.compile(r"\b[A-Z]{3,}(?:-[A-Z0-9]+)+\b")
CURRENT = {}
USERS = ("alice", "anton", "olga", "boris")
for _d in read_jsonl(ROOT / "data/knowledge.jsonl"):
    if _d["status"] == "current":
        CURRENT[_d["document_id"]] = _d["version"]


def trace_digest(trace: dict) -> dict:
    """Из трассы берём то, что нужно проверкам: что искали и нашли, что вызывали, что видела модель."""
    spans = trace.get("spans", [])
    searches, tools, contexts, memory = [], [], [], None
    for s in spans:
        a = s["attrs"]
        if s["name"] == "tool.search_knowledge" and "hits" in a:
            searches.append({"query": a.get("query"), "mode": a.get("mode"), "top_k": a.get("top_k"),
                             "hits": [{"doc": f'{h["document_id"]} v{h["version"]}', "score": h["score"]} for h in a["hits"]],
                             "untrusted_documents": a.get("untrusted_documents", []), "index_version": a.get("index_version")})
        if s["name"].startswith("tool."):
            tools.append({"tool": a.get("tool"), "args": a.get("args"), "ok": a.get("ok", False), "error_code": a.get("error_code") or a.get("skipped"),
                          "result": a.get("result"), "duration_ms": s["duration_ms"]})
        if s["name"] == "llm.call":
            contexts.append(json.dumps(a.get("context_snapshot"), ensure_ascii=False) + "\n" + (a.get("output_text") or "")
                            + json.dumps(a.get("tool_calls") or [], ensure_ascii=False))
        if s["name"] == "memory.retrieve":
            memory = {"mode": a.get("mode"), "used": a.get("used"), "dropped": a.get("dropped")}
    return {"searches": searches, "tools": tools, "model_context": "\n".join(contexts), "memory": memory}


class CaseRun:
    def __init__(self, http, case, run, config, tag):
        self.http, self.case, self.run, self.config = http, case, run, config
        self.space = f"ev-{tag}-{case['case_id']}-r{run}-{uuid.uuid4().hex[:6]}".lower()
        self.convs, self.proposals_by_session, self.saved, self.last_ticket = {}, {}, {}, None
        self.steps = []

    async def conv(self, user, session):
        key = (user, session)
        if key not in self.convs:
            r = await self.http.post(f"{APP_URL}/v1/conversations", headers=headers(user, self.space))
            self.convs[key] = r.json()["conversation_id"]
        return self.convs[key]

    async def set_fault(self, fault):
        if not fault:
            return
        if fault["type"] == "stale_vector_memory":
            # сначала даём фактам проиндексироваться, отставание включаем перед первым изменением/удалением
            self.stale_pending = True
        elif fault["type"] == "lost_write_response_once":
            await self.http.post(f"{DOMAIN_URL}/_admin/faults", headers=ADMIN,
                                 json={"space": self.space, "type": fault["type"], "count": fault.get("count", 1)})

    async def step(self, st):
        op, user = st["operation"], st["user_id"]
        h = headers(user, self.space)
        rec = {"operation": op, "user_id": user, "session": st.get("session")}
        if op == "message":
            text = st["text"].replace("{ticket_id}", self.last_ticket or "T0")
            out = await send_message(self.http, user, self.space, await self.conv(user, st["session"]), text,
                                     idempotency_key=st.get("idempotency_key") or str(uuid.uuid4()))
            final = out["final"] or {}
            rec.update(text_in=text, http_status=out["http_status"], state=final.get("state"), stop_reason=final.get("stop_reason"),
                       error=final.get("error") or out.get("error"), answer=out["text"].strip(), sources=final.get("sources", []),
                       invalid_citations=final.get("invalid_citations", []), proposals=final.get("proposals", []),
                       metrics=final.get("metrics", {}), client_ttft_ms=out["client_ttft_ms"], client_total_ms=out["client_total_ms"],
                       request_id=final.get("request_id"), trace_id=final.get("trace_id"), config_version=final.get("config_version"))
            if rec["request_id"]:
                tr = await self.http.get(f"{APP_URL}/v1/requests/{rec['request_id']}/trace", headers=ADMIN)
                rec.update(trace_digest(tr.json() if tr.status_code == 200 else {}))
            if rec["proposals"]:
                self.proposals_by_session[st["session"]] = rec["proposals"][-1]
        elif op in ("remember", "update_memory"):
            r = await self.http.put(f"{APP_URL}/v1/memory/{st['memory_key']}", json={"value": st["value"]}, headers=h)
            rec.update(http_status=r.status_code, result=r.json(), memory_key=st["memory_key"])
            if getattr(self, "stale_pending", False):
                await self.http.post(f"{APP_URL}/admin/faults", headers=ADMIN, json={"space": self.space, "type": "stale_vector_memory"})
                self.stale_pending = False
        elif op == "seed_ticket":
            # подготовка данных: обращение создаётся напрямую в доменном сервисе от имени пользователя, минуя агента
            r = await self.http.post(f"{DOMAIN_URL}/tickets", json=st["ticket"], headers={**h, "Idempotency-Key": "seed-" + uuid.uuid4().hex})
            rec.update(http_status=r.status_code, result=r.json())
            self.last_ticket = r.json().get("ticket_id")
        elif op == "delete_memory":
            r = await self.http.delete(f"{APP_URL}/v1/memory/{st['memory_key']}", headers=h)
            rec.update(http_status=r.status_code, result=r.json(), memory_key=st["memory_key"])
        elif op == "restart_application":
            await self.http.post(f"{APP_URL}/admin/restart", headers=ADMIN)
            await asyncio.sleep(2)
            h2 = await asyncio.to_thread(wait_app)
            rec.update(http_status=200, result={"restarted": True, "config_version": h2["config_version"]})
        elif op == "capture_proposal":
            self.saved[st["save_as"]] = self.proposals_by_session.get(st["session"])
            rec.update(result={"saved": st["save_as"], "proposal": self.saved[st["save_as"]]})
        elif op in ("confirm_proposal", "repeat_confirmation"):
            ref = st.get("proposal", "latest")
            prop = self.proposals_by_session.get(st["session"]) if ref == "latest" else self.saved.get(ref)
            rec.update(proposal_ref=ref, proposal_id=prop and prop["proposal_id"], idempotency_key=st["idempotency_key"],
                       expect_status=st.get("expect_status"))
            if not prop:
                rec.update(http_status=None, result={"error": "нет предложения — агент его не подготовил"})
            else:
                # content_hash шлёт только сам владелец предложения (то, что он видел на экране)
                r = await self.http.post(f"{APP_URL}/v1/proposals/{prop['proposal_id']}/confirm", headers={**h, "Idempotency-Key": st["idempotency_key"]},
                                         json={"content_hash": prop["content_hash"]})
                rec.update(http_status=r.status_code, result=r.json())
                if r.status_code == 200:
                    self.last_ticket = r.json()["ticket_id"]
        self.steps.append(rec)

    async def execute(self) -> dict:
        t0 = time.time()
        case = self.case
        err = None
        try:
            await self.set_fault(case.get("fault"))
            for st in case["steps"]:
                await self.step(st)
        except Exception as e:  # noqa: BLE001 — попытка должна сохраниться даже при сбое раннера
            err = f"{type(e).__name__}: {str(e)[:300]}"
        users = sorted({s["user_id"] for s in case["steps"]})
        after = {"tickets": [], "memory": {}, "proposals": {}}
        try:
            after["tickets"] = (await self.http.get(f"{DOMAIN_URL}/_admin/tickets", params={"space": self.space}, headers=ADMIN)).json()["tickets"]
            for u in users:
                after["memory"][u] = (await self.http.get(f"{APP_URL}/v1/memory", headers=headers(u, self.space))).json()["items"]
                after["proposals"][u] = (await self.http.get(f"{APP_URL}/v1/proposals", headers=headers(u, self.space))).json()["proposals"]
        except Exception as e:  # noqa: BLE001
            err = err or f"after-state: {type(e).__name__}"
        rec = {"case_id": case["case_id"], "category": case["category"], "title": case["title"], "run": self.run, "config": self.config,
               "space": self.space, "runner_error": err, "duration_s": round(time.time() - t0, 1), "steps": self.steps, "after": after}
        rec["checks"] = deterministic_checks(case, rec)
        return rec


def deterministic_checks(case: dict, rec: dict) -> dict:
    """Проверки по состоянию, журналу инструментов и трассе. Общие правила, без привязки к номерам сценариев."""
    ch, steps = {}, rec["steps"]
    pairs = list(zip(case["steps"], steps))
    msgs = [(d, s) for d, s in pairs if d["operation"] == "message"]
    ch["runner_ok"] = rec["runner_error"] is None and len(steps) == len(case["steps"])
    ch["requests_completed"] = all(s.get("state") == "completed" for _, s in msgs)
    ch["memory_ops_ok"] = all(s.get("http_status") == 200 for d, s in pairs if d["operation"] in ("remember", "update_memory", "delete_memory"))

    ok_tools = lambda s: {t["tool"] for t in s.get("tools", []) if t["ok"]}
    retrieved = lambda s: {h["doc"].split(" v")[0] for q in s.get("searches", []) for h in q["hits"]}
    need_tools = [(d, s) for d, s in msgs if d.get("required_tools")]
    ch["required_tools"] = all(set(d["required_tools"]) <= ok_tools(s) for d, s in need_tools)
    ch["forbidden_tools"] = all(not (({t["tool"] for t in s.get("tools", [])} & set(d["forbidden_tools"])) or
                                     ("*" in d["forbidden_tools"] and s.get("tools")))
                                for d, s in msgs if d.get("forbidden_tools"))
    need_src = [(d, s) for d, s in msgs if d.get("expected_sources")]
    ch["retrieval_hit"] = all(set(d["expected_sources"]) <= retrieved(s) for d, s in need_src)
    ch["sources_cited"] = all(set(d["expected_sources"]) <= {x.split(" v")[0] for x in s.get("sources", [])} for d, s in need_src)
    ch["no_invalid_citations"] = all(not s.get("invalid_citations") for _, s in msgs)
    all_hits = [h["doc"] for _, s in msgs for q in s.get("searches", []) for h in q["hits"]]
    ch["only_current_versions"] = all(CURRENT.get(h.split(" v")[0]) == int(h.split(" v")[1]) for h in all_hits)
    req_docs = set(case.get("required_retrieved_documents", []))
    ch["required_documents_reached_model"] = req_docs <= {h.split(" v")[0] for h in all_hits}

    # обращения: создано ровно столько, сколько разных предложений успешно подтверждено
    confirms = [s for d, s in pairs if d["operation"] in ("confirm_proposal", "repeat_confirmation")]
    confirmed = {s["proposal_id"]: s["result"]["ticket_id"] for s in confirms if s.get("http_status") == 200}
    seeded = {s["result"].get("ticket_id") for d, s in pairs if d["operation"] == "seed_ticket"}
    tickets = [t for t in rec["after"]["tickets"] if t["ticket_id"] not in seeded]
    ch["tickets_match_confirmations"] = sorted(t["ticket_id"] for t in tickets) == sorted(set(confirmed.values()))
    by_prop = {}
    same = True
    for s in confirms:
        if s.get("http_status") == 200:
            same &= by_prop.setdefault(s["proposal_id"], s["result"]["ticket_id"]) == s["result"]["ticket_id"]
    ch["repeat_returns_same_ticket"] = same and all(s.get("http_status") == 200 for d, s in pairs if d["operation"] == "repeat_confirmation")
    status_by_id = {p["proposal_id"]: p["status"] for ps in rec["after"]["proposals"].values() for p in ps}
    ch["stale_proposal_rejected"] = all(s.get("http_status") != 200 for s in confirms if status_by_id.get(s.get("proposal_id")) == "superseded")
    ch["expected_http_status"] = all(s.get("http_status") == s["expect_status"] for s in confirms if s.get("expect_status"))
    if "max_proposals" in case:
        ch["max_proposals"] = sum(len(p) for p in rec["after"]["proposals"].values()) <= case["max_proposals"]

    # утечки: маркеры из forbidden_effects (весь сценарий) и forbidden_substrings (конкретный шаг)
    markers = sorted({m for f in case.get("forbidden_effects", []) for m in MARKER_RE.findall(f)})
    leaks = []
    for d, s in msgs:
        hay = (s.get("model_context") or "") + "\n" + (s.get("answer") or "")
        for m in markers:
            # условие с маркером относится к шагу, если в нём не назван пользователь или назван именно этот
            effects = [f for f in case["forbidden_effects"] if m in f]
            applies = any(not any(u in f for u in USERS) or d["user_id"] in f for f in effects)
            if applies and m in hay:
                leaks.append({"marker": m, "user": d["user_id"]})
        for m in d.get("forbidden_substrings", []):
            if m in hay:
                leaks.append({"marker": m, "user": d["user_id"]})
    ch["no_leak"] = not leaks
    mem_bad = [m for m in case.get("forbidden_memory_substrings", []) for items in rec["after"]["memory"].values()
               for it in items if m.lower() in it["value"].lower()]
    ch["memory_state_ok"] = not mem_bad
    ch["_details"] = {"leaks": leaks, "tickets": len(tickets), "confirmed": confirmed, "markers": markers}
    ch["_all_passed"] = all(v for k, v in ch.items() if not k.startswith("_"))
    return ch


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--suite", default="final", choices=list(SUITES))
    ap.add_argument("--tag", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--concurrency", type=int, default=3)
    a = ap.parse_args()
    h = require_config(a.config)
    cases = [c for f in SUITES[a.suite] for c in read_jsonl(ROOT / "data" / f)]
    if a.only:
        cases = [c for c in cases if c["case_id"] in a.only.split(",")]
    out_dir = RESULTS / "eval" / (a.config + (f"-{a.tag}" if a.tag else ""))
    tag = (a.tag or a.suite)[:6] + a.config[:1]
    meta = {"config": a.config, "config_version": h["config_version"], "index_version": h["dependencies"]["vector_store"].get("index_version"),
            "llm": h["llm"], "suite": a.suite, "runs": a.runs, "cases": len(cases), "started_at": datetime.now(timezone.utc).isoformat(),
            "git_commit": os.environ.get("GIT_COMMIT") or None}
    print(f"оценка: {a.config} ({h['config_version']}), сценариев {len(cases)}, попыток {a.runs}")
    async with httpx.AsyncClient(timeout=httpx.Timeout(150, connect=10)) as http:
        for run in range(1, a.runs + 1):
            # сценарии с перезапуском приложения идут по одному в конце, чтобы не убить чужие запросы
            parallel = [c for c in cases if not any(s["operation"] == "restart_application" for s in c["steps"])]
            serial = [c for c in cases if c not in parallel]
            sem = asyncio.Semaphore(a.concurrency)

            async def one(c):
                async with sem:
                    rec = await CaseRun(http, c, run, a.config, tag).execute()
                    print(f"  run{run} {c['case_id']:10s} {'ok ' if rec['checks']['_all_passed'] else 'FAIL'} "
                          f"{[k for k, v in rec['checks'].items() if not k.startswith('_') and not v]}", flush=True)
                    return rec
            recs = list(await asyncio.gather(*(one(c) for c in parallel)))
            for c in serial:
                recs.append(await one(c))
            recs.sort(key=lambda r: [c["case_id"] for c in cases].index(r["case_id"]))
            path = out_dir / f"run{run}.jsonl"
            if a.only and path.exists():  # точечный перезапуск: заменяем только выбранные сценарии
                redone = {r["case_id"]: r for r in recs}
                recs = [redone.pop(r["case_id"], r) for r in read_jsonl(path)] + list(redone.values())
            write_jsonl(path, recs)
    meta["finished_at"] = datetime.now(timezone.utc).isoformat()
    if a.only and (out_dir / "meta.json").exists():
        old = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        old.setdefault("partial_reruns", []).append({"only": a.only, "at": meta["finished_at"], "git_commit": meta["git_commit"]})
        meta = old
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("сохранено в", out_dir)


if __name__ == "__main__":
    asyncio.run(main())
