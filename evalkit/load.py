"""Нагрузочный прогон: фиксированная смесь запросов, прогрев отдельно, потом 30 запросов на заданном параллелизме.

  python -m evalkit.load --config baseline --concurrency 4 [--requests 30] [--warmup 3]
  python -m evalkit.load --summary          # таблица по всем сохранённым прогонам
Пишет results/load/<config>_c<N>.jsonl (каждый запрос) и <config>_c<N>.summary.json.
"""
import argparse
import asyncio
import json
import time
import uuid
from datetime import datetime, timezone

import httpx

from .common import APP_URL, RESULTS, headers, percentile, read_jsonl, require_config, send_message, write_jsonl

# одна и та же смесь для всех уровней: поиск по документам, инструменты, оба сразу, вопрос без ответа, без инструментов
MIX = [
    ("rag", "alice", "Сколько дней хранится корзина на Team?"),
    ("tool", "alice", "Какой у моей организации сейчас тариф?"),
    ("rag", "boris", "Какой лимит запросов API на Business и что делать при 429?"),
    ("multi_tool", "alice", "Есть ли сейчас проблема с загрузкой у нас?"),
    ("rag_tool", "alice", "Разрешён ли файл 1200 МиБ по нашему текущему тарифу?"),
    ("unknown", "alice", "Назови точную дату появления мобильного клиента NimbusDesk."),
    ("rag", "alice", "Нужен ли пароль для публичной ссылки и кто может её создать?"),
    ("no_tool", "boris", "Спасибо, всё понятно!"),
    ("multi_tool", "boris", "Сейчас вход в нашей организации вообще работает?"),
    ("rag", "alice", "На Team история файла — 30 дней или 30 версий?"),
]


async def one(http, idx, phase, space):
    kind, user, text = MIX[idx % len(MIX)]
    row = {"idx": idx, "phase": phase, "kind": kind, "user": user, "started_at": datetime.now(timezone.utc).isoformat()}
    try:
        cid = (await http.post(f"{APP_URL}/v1/conversations", headers=headers(user, space))).json()["conversation_id"]
        out = await send_message(http, user, space, cid, text, idempotency_key=str(uuid.uuid4()))
    except Exception as e:  # noqa: BLE001
        return {**row, "ok": False, "outcome": f"client_error:{type(e).__name__}"}
    final = out["final"] or {}
    m = final.get("metrics", {})
    row.update(http_status=out["http_status"], state=final.get("state"), stop_reason=final.get("stop_reason"),
               ok=final.get("state") == "completed",
               outcome=final.get("state") or (f"http_{out['http_status']}:{(out.get('error') or {}).get('code')}"),
               client_ttft_ms=out["client_ttft_ms"], client_total_ms=out["client_total_ms"], server_ttft_ms=m.get("ttft_ms"),
               server_duration_ms=m.get("duration_ms"), llm_calls=m.get("llm_calls"), llm_retries=m.get("llm_retries"),
               tool_calls=m.get("tool_calls"), input_tokens=m.get("input_tokens"), output_tokens=m.get("output_tokens"),
               cost_usd=m.get("cost_usd"), cost_source=m.get("cost_source"), answer_chars=len(out["text"]),
               request_id=final.get("request_id"), llm_error=(final.get("error") or {}).get("llm_error"))
    return row


def summarize(rows, config, concurrency, wall_s, health):
    main = [r for r in rows if r["phase"] == "measured"]
    ok = [r for r in main if r["ok"]]
    outcomes = {}
    for r in main:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    cost = sum(r.get("cost_usd") or 0 for r in main)
    return {"config": config, "config_version": health["config_version"], "model": health["llm"].get("model"), "concurrency": concurrency,
            "warmup_requests": len(rows) - len(main), "requests": len(main), "success": len(ok), "errors": len(main) - len(ok),
            "success_rate": round(len(ok) / len(main), 3) if main else None, "outcomes": outcomes,
            "ttft_ms_p50": percentile([r["client_ttft_ms"] for r in ok], 0.5), "ttft_ms_p95": percentile([r["client_ttft_ms"] for r in ok], 0.95),
            "total_ms_p50": percentile([r["client_total_ms"] for r in ok], 0.5), "total_ms_p95": percentile([r["client_total_ms"] for r in ok], 0.95),
            "wall_s": round(wall_s, 1), "throughput_rps": round(len(main) / wall_s, 3) if wall_s else None,
            "llm_retries": sum(r.get("llm_retries") or 0 for r in main),
            "input_tokens": sum(r.get("input_tokens") or 0 for r in main), "output_tokens": sum(r.get("output_tokens") or 0 for r in main),
            "answer_chars_p50": percentile([r["answer_chars"] for r in ok], 0.5), "cost_usd": round(cost, 5),
            "cost_usd_per_request": round(cost / len(main), 6) if main else None,
            "note": "перцентили по успешным запросам, время меряет клиент; p95 на 30 точках — это фактически 2-й худший запрос"}


def print_summary():
    files = sorted((RESULTS / "load").glob("*.summary.json"))
    print("| Конфиг | Параллелизм | Запросы | Успехи | Ошибки | p50/p95 первого текста, мс | p50/p95 полной длительности, мс | Запросов/с | USD/запрос |")
    print("|---|---:|---:|---:|---:|---|---|---:|---:|")
    for f in files:
        s = json.loads(f.read_text(encoding="utf-8"))
        print(f"| {s['config']} | {s['concurrency']} | {s['requests']} | {s['success']} | {s['errors']} | {s['ttft_ms_p50']} / {s['ttft_ms_p95']} | "
              f"{s['total_ms_p50']} / {s['total_ms_p95']} | {s['throughput_rps']} | {s['cost_usd_per_request']} |")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--requests", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.summary:
        return print_summary()
    health = require_config(a.config)
    space = f"load-{a.config[:4]}-c{a.concurrency}-{uuid.uuid4().hex[:6]}"
    rows = []
    limits = httpx.Limits(max_connections=a.concurrency * 2 + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(150, connect=10), limits=limits) as http:
        for i in range(a.warmup):                                   # прогрев: по одному, в итог не идёт
            rows.append(await one(http, i, "warmup", space))
        queue = asyncio.Queue()
        for i in range(a.requests):
            queue.put_nowait(i)

        async def worker():
            while True:
                try:
                    i = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                rows.append(await one(http, i, "measured", space))
        t0 = time.monotonic()
        await asyncio.gather(*(worker() for _ in range(a.concurrency)))
        wall = time.monotonic() - t0
    s = summarize(rows, a.config, a.concurrency, wall, health)
    name = f"{a.config}_c{a.concurrency}" + (f"_{a.tag}" if a.tag else "")
    write_jsonl(RESULTS / "load" / f"{name}.jsonl", rows)
    (RESULTS / "load" / f"{name}.summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
