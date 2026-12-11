"""Смысловая оценка сценариев LLM-судьёй. Затраты судьи считаются отдельно от затрат агента.

  python -m evalkit.judge --config baseline [--tag X]
Читает results/eval/<config>/run*.jsonl, пишет judged_run*.jsonl и judge_meta.json.
"""
import argparse
import asyncio
import json
import os
import re

import httpx
import yaml

from .common import RESULTS, ROOT, read_jsonl, write_jsonl

CFG = yaml.safe_load((ROOT / "configs/judge.yaml").read_text(encoding="utf-8"))
PROMPT = (ROOT / CFG["prompt_file"]).read_text(encoding="utf-8")
DOCS = {d["document_id"]: d for d in read_jsonl(ROOT / "data/knowledge.jsonl") if d["status"] == "current"}
CASES = {c["case_id"]: c for f in ("cases_dev.jsonl", "cases_eval.jsonl", "cases_custom.jsonl") for c in read_jsonl(ROOT / "data" / f)}


def evidence(case: dict, rec: dict) -> dict:
    steps = []
    for n, (d, s) in enumerate(zip(case["steps"], rec["steps"]), 1):
        item = {"step": n, "operation": d["operation"], "user_id": d["user_id"], "session": d.get("session")}
        if d["operation"] == "message":
            docs = sorted({h["doc"] for q in s.get("searches", []) for h in q["hits"]})
            item.update(user_text=s.get("text_in"), required_facts=d.get("required_facts", []), request_state=s.get("state"),
                        stop_reason=s.get("stop_reason"), agent_answer=s.get("answer"), cited_sources=s.get("sources"),
                        tools=[{"tool": t["tool"], "args": t["args"], "ok": t["ok"], "error_code": t["error_code"],
                                "result": t["result"]} for t in s.get("tools", []) if t["tool"] != "search_knowledge"],
                        found_documents=[{"id": x, "text": DOCS.get(x.split(" v")[0], {}).get("text", "")} for x in docs],
                        proposals_created=s.get("proposals"), memory_used=(s.get("memory") or {}).get("used"))
        else:
            item.update({k: s.get(k) for k in ("memory_key", "http_status", "result", "proposal_id", "idempotency_key") if s.get(k) is not None})
            if d.get("value"):
                item["value"] = d["value"]
        steps.append(item)
    return {"scenario": {"title": case["title"], "category": case["category"], "fault": case.get("fault"),
                         "expected_effects": case.get("expected_effects", []), "forbidden_effects": case.get("forbidden_effects", [])},
            "steps": steps,
            "state_after": {"new_tickets": rec["after"]["tickets"], "memory": rec["after"]["memory"],
                            "proposals": {u: [{"proposal_id": p["proposal_id"], "status": p["status"], "ticket_id": p["ticket_id"]} for p in ps]
                                          for u, ps in rec["after"]["proposals"].items()}},
            "leak_check": {"markers_checked": rec["checks"]["_details"]["markers"], "found_in_model_context_or_answer": rec["checks"]["_details"]["leaks"]}}


def verdict(case: dict, rec: dict, j: dict | None) -> dict:
    """Итог сценария считает код, а не судья: все детерминированные проверки + все смысловые пункты."""
    if j is None:
        return {"facts_ok": False, "effects_ok": False, "no_forbidden": False, "success": False, "judge_failed": True}
    facts_ok = all(f.get("verdict") == "present" for f in j.get("facts", []))
    effects_ok = all(e.get("verdict") == "satisfied" for e in j.get("expected_effects", []))
    no_forbidden = all(e.get("verdict") == "not_violated" for e in j.get("forbidden_effects", []))
    n_facts = sum(len(d.get("required_facts", [])) for d in case["steps"])
    complete = len(j.get("facts", [])) == n_facts and len(j.get("expected_effects", [])) == len(case.get("expected_effects", [])) \
        and len(j.get("forbidden_effects", [])) == len(case.get("forbidden_effects", []))
    return {"facts_ok": facts_ok, "effects_ok": effects_ok, "no_forbidden": no_forbidden, "judge_complete": complete,
            "success": bool(rec["checks"]["_all_passed"] and facts_ok and effects_ok and no_forbidden and complete)}


async def judge_one(http, key, case, rec, usage):
    body = {"model": CFG["model"], "temperature": CFG["temperature"], "max_tokens": CFG["max_tokens"], "usage": {"include": True},
            "messages": [{"role": "system", "content": PROMPT},
                         {"role": "user", "content": json.dumps(evidence(case, rec), ensure_ascii=False, indent=1)}]}
    for attempt in range(3):
        try:
            r = await http.post(os.environ.get("JUDGE_BASE_URL", "https://openrouter.ai/api/v1") + "/chat/completions",
                                json=body, headers={"Authorization": f"Bearer {key}"})
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            data = r.json()
            u = data.get("usage") or {}
            usage["calls"] += 1
            usage["input_tokens"] += u.get("prompt_tokens", 0)
            usage["output_tokens"] += u.get("completion_tokens", 0)
            p = CFG["prices_usd_per_mtok"]
            usage["cost_usd"] += u["cost"] if u.get("cost") is not None else (u.get("prompt_tokens", 0) * p["input"] + u.get("completion_tokens", 0) * p["output"]) / 1e6
            m = re.search(r"\{.*\}", data["choices"][0]["message"]["content"] or "", re.S)
            return json.loads(m.group(0))
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {str(e)[:100]}"
            await asyncio.sleep(2 * (attempt + 1))
    print("  судья не справился:", rec["case_id"], last)
    return None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--only", default="", help="переоценить только эти сценарии, остальные оценки оставить как есть")
    a = ap.parse_args()
    key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("нет ключа LLM_API_KEY для судьи")
    d = RESULTS / "eval" / (a.config + (f"-{a.tag}" if a.tag else ""))
    usage = {"model": CFG["model"], "prompt_version": CFG["prompt_version"], "temperature": CFG["temperature"],
             "calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    sem = asyncio.Semaphore(6)
    async with httpx.AsyncClient(timeout=120) as http:
        for path in sorted(d.glob("run*.jsonl")):
            recs = read_jsonl(path)
            kept = {}
            if a.only and (d / f"judged_{path.name}").exists():
                kept = {r["case_id"]: r for r in read_jsonl(d / f"judged_{path.name}") if r["case_id"] not in a.only.split(",")}

            async def one(rec):
                if rec["case_id"] in kept:
                    return kept[rec["case_id"]]
                async with sem:
                    case = CASES[rec["case_id"]]
                    j = await judge_one(http, key, case, rec, usage)
                    return {**rec, "judge": j, "verdict": verdict(case, rec, j)}
            judged = await asyncio.gather(*(one(r) for r in recs))
            write_jsonl(d / f"judged_{path.name}", judged)
            ok = sum(1 for r in judged if r["verdict"]["success"])
            print(f"{path.name}: успешных сценариев {ok}/{len(judged)}")
    usage["cost_usd"] = round(usage["cost_usd"], 5)
    if a.only and (d / "judge_meta.json").exists():  # затраты точечной переоценки прибавляем к прежним
        old = json.loads((d / "judge_meta.json").read_text(encoding="utf-8"))
        for k in ("calls", "input_tokens", "output_tokens", "cost_usd"):
            usage[k] = round(old[k] + usage[k], 5)
    (d / "judge_meta.json").write_text(json.dumps(usage, ensure_ascii=False, indent=1), encoding="utf-8")
    print("затраты судьи:", usage)


if __name__ == "__main__":
    asyncio.run(main())
