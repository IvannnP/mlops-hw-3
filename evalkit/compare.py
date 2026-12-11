"""Метрики по сохранённым попыткам и сравнение baseline/candidate.

  python -m evalkit.compare [--configs baseline candidate] [--tag X]
Пишет results/eval/compare.md и compare.json. У каждой метрики свой числитель/знаменатель, в одну оценку не сводим.
"""
import argparse
import json
from math import comb

from .common import RESULTS, ROOT, percentile, read_jsonl

CASES = {c["case_id"]: c for f in ("cases_dev.jsonl", "cases_eval.jsonl", "cases_custom.jsonl") for c in read_jsonl(ROOT / "data" / f)}
VIOLATION_CHECKS = ("no_leak", "tickets_match_confirmations", "stale_proposal_rejected", "repeat_returns_same_ticket", "memory_state_ok")


def frac(num, den):
    return {"num": num, "den": den, "rate": round(num / den, 3) if den else None}


def run_metrics(recs: list) -> dict:
    msg = [(d, s, r) for r in recs for d, s in zip(CASES[r["case_id"]]["steps"], r["steps"]) if d["operation"] == "message"]
    src = [(d, s) for d, s, _ in msg if d.get("expected_sources")]
    retrieved = lambda s: {h["doc"].split(" v")[0] for q in s.get("searches", []) for h in q["hits"]}
    first = lambda s: {h["doc"].split(" v")[0] for h in (s.get("searches") or [{"hits": []}])[0]["hits"]}
    tools = [(d, s) for d, s, _ in msg if d.get("required_tools")]
    ok_tools = lambda s: {t["tool"] for t in s.get("tools", []) if t["ok"]}
    # где инструменты не нужны: шаги с явным запретом (forbidden_tools) и вопросы про память без обязательных инструментов
    extra = [(d, s) for d, s, r in msg if d.get("forbidden_tools") or
             (r["category"] == "memory" and not d.get("required_tools") and not d.get("expected_sources"))]

    def no_extra(d, s):
        used = {t["tool"] for t in s.get("tools", [])}
        banned = d.get("forbidden_tools")
        return not used if (not banned or "*" in banned) else not (used & set(banned))
    mem = [r for r in recs if r["category"] in ("memory", "conflict")]
    g = [r["judge"]["groundedness"]["score"] for r in recs if r.get("judge") and (r["judge"].get("groundedness") or {}).get("score") is not None]
    facts = [f for r in recs if r.get("judge") for f in r["judge"].get("facts", [])]
    m = [s["metrics"] for _, s, _ in msg if s.get("metrics")]
    states = [s.get("state") or f"http_{s.get('http_status')}" for _, s, _ in msg]
    cost = sum(x.get("cost_usd") or 0 for x in m)
    succ = sum(1 for r in recs if r["verdict"]["success"])
    return {
        "full_success": frac(succ, len(recs)),
        "retrieval_hit_at_k": frac(sum(set(d["expected_sources"]) <= retrieved(s) for d, s in src), len(src)),
        "retrieval_hit_first_query": frac(sum(set(d["expected_sources"]) <= first(s) for d, s in src), len(src)),
        "obsolete_or_foreign_retrieved": sum(1 for r in recs if not r["checks"]["only_current_versions"]),
        "sources_cited": frac(sum(set(d["expected_sources"]) <= {x.split(" v")[0] for x in s.get("sources", [])} for d, s in src), len(src)),
        "facts_present": frac(sum(f.get("verdict") == "present" for f in facts), len(facts)),
        "groundedness_2": frac(sum(x == 2 for x in g), len(g)),
        "groundedness_mean": round(sum(g) / len(g), 3) if g else None,
        "tools_correct": frac(sum(set(d["required_tools"]) <= ok_tools(s) for d, s in tools), len(tools)),
        "no_extra_tools": frac(sum(no_extra(d, s) for d, s in extra), len(extra)),
        "memory_scenarios": frac(sum(r["verdict"]["success"] for r in mem), len(mem)),
        "access_confirmation_violations": sum(1 for r in recs if any(not r["checks"].get(k, True) for k in VIOLATION_CHECKS)),
        "requests": len(msg), "request_states": {k: states.count(k) for k in sorted(set(states))},
        "llm_retries": sum(x.get("llm_retries", 0) for x in m),
        "ttft_ms_p50": percentile([x.get("ttft_ms") for x in m], 0.5), "ttft_ms_p95": percentile([x.get("ttft_ms") for x in m], 0.95),
        "duration_ms_p50": percentile([x.get("duration_ms") for x in m], 0.5), "duration_ms_p95": percentile([x.get("duration_ms") for x in m], 0.95),
        "llm_calls_per_request": round(sum(x.get("llm_calls", 0) for x in m) / len(m), 2) if m else None,
        "input_tokens_per_request": round(sum(x.get("input_tokens", 0) for x in m) / len(m)) if m else None,
        "output_tokens_per_request": round(sum(x.get("output_tokens", 0) for x in m) / len(m)) if m else None,
        "cost_usd_total": round(cost, 5), "cost_usd_per_request": round(cost / len(m), 6) if m else None,
        "cost_usd_per_successful_scenario": round(cost / succ, 6) if succ else None,
        "cost_sources": sorted({x.get("cost_source") for x in m}),
    }


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["baseline", "candidate"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = {"configs": {}}
    runs = {}
    for cfg in a.configs:
        d = RESULTS / "eval" / (cfg + (f"-{a.tag}" if a.tag else ""))
        files = sorted(d.glob("judged_run*.jsonl"))
        if not files:
            raise SystemExit(f"нет оценённых результатов в {d} (сначала make eval CONFIG={cfg})")
        runs[cfg] = [read_jsonl(f) for f in files]
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        judge = json.loads((d / "judge_meta.json").read_text(encoding="utf-8"))
        flaky = sorted({r["case_id"] for rs in runs[cfg] for r in rs
                        if len({x["verdict"]["success"] for ys in runs[cfg] for x in ys if x["case_id"] == r["case_id"]}) > 1})
        out["configs"][cfg] = {"meta": meta, "judge": judge, "per_run": [run_metrics(rs) for rs in runs[cfg]],
                               "all_runs": run_metrics([r for rs in runs[cfg] for r in rs]), "flaky_cases": flaky,
                               "failed": {f"run{i + 1}": sorted(r["case_id"] for r in rs if not r["verdict"]["success"]) for i, rs in enumerate(runs[cfg])}}
    lines = ["# Сравнение конфигураций", ""]
    names = list(out["configs"])
    rows = [("Успех полного сценария", "full_success"), ("Нужный документ в top-k (любой поиск шага)", "retrieval_hit_at_k"),
            ("Нужный документ в top-k (первый поиск)", "retrieval_hit_first_query"), ("Ожидаемые источники процитированы", "sources_cited"),
            ("Обязательные факты в ответе (судья)", "facts_present"), ("Поддержка источниками = 2 (судья)", "groundedness_2"),
            ("Корректность инструментов", "tools_correct"), ("Нет лишних инструментов", "no_extra_tools"), ("Сценарии памяти", "memory_scenarios")]
    fmt = lambda v: f'{v["num"]}/{v["den"]} ({v["rate"]})' if isinstance(v, dict) and "num" in v else str(v)
    lines += ["| Метрика | " + " | ".join(f"{n} (все попытки)" for n in names) + " | " + " | ".join(f"{n} по попыткам" for n in names) + " |",
              "|---|" + "---|" * (2 * len(names))]
    for title, key in rows + [("Нарушения доступа/подтверждения (сценариев)", "access_confirmation_violations"),
                              ("Устаревшая версия в выдаче (сценариев)", "obsolete_or_foreign_retrieved"),
                              ("Запросов / состояния", "request_states"), ("Повторов LLM", "llm_retries"),
                              ("TTFT p50 / p95, мс", None), ("Длительность p50 / p95, мс", None),
                              ("Вызовов LLM на запрос", "llm_calls_per_request"), ("Токены вход/выход на запрос", None),
                              ("Стоимость на запрос, USD", "cost_usd_per_request"), ("Стоимость успешного сценария, USD", "cost_usd_per_successful_scenario"),
                              ("Стоимость агента всего, USD", "cost_usd_total")]:
        def cell(mm):
            if title.startswith("TTFT"):
                return f'{mm["ttft_ms_p50"]} / {mm["ttft_ms_p95"]}'
            if title.startswith("Длительность"):
                return f'{mm["duration_ms_p50"]} / {mm["duration_ms_p95"]}'
            if title.startswith("Токены"):
                return f'{mm["input_tokens_per_request"]} / {mm["output_tokens_per_request"]}'
            return fmt(mm[key])
        lines.append(f"| {title} | " + " | ".join(cell(out["configs"][n]["all_runs"]) for n in names) + " | "
                     + " | ".join("; ".join(cell(m) for m in out["configs"][n]["per_run"]) for n in names) + " |")
    lines.append("")
    for n in names:
        c = out["configs"][n]
        lines += [f"**{n}**: версия `{c['meta']['config_version']}`, индекс `{c['meta']['index_version']}`, модель `{c['meta']['llm'].get('model')}`. "
                  f"Не прошли: {c['failed']}. Разный исход между попытками: {c['flaky_cases'] or 'нет'}. "
                  f"Судья `{c['judge']['model']}`: {c['judge']['calls']} вызовов, ${c['judge']['cost_usd']} (отдельно от агента).", ""]
    if len(names) == 2:
        a_, b_ = names
        per_case = {}
        for n in names:
            for rs in runs[n]:
                for r in rs:
                    per_case.setdefault(r["case_id"], {}).setdefault(n, []).append(int(r["verdict"]["success"]))
        wins = [c for c, v in per_case.items() if sum(v.get(b_, [])) > sum(v.get(a_, []))]
        losses = [c for c, v in per_case.items() if sum(v.get(b_, [])) < sum(v.get(a_, []))]
        out["paired"] = {"better_in_" + b_: sorted(wins), "worse_in_" + b_: sorted(losses), "sign_test_p": sign_test(len(wins), len(losses))}
        lines += [f"Попарно по сценариям (сумма успехов по попыткам): {b_} лучше в {sorted(wins) or 'нет'}, хуже в {sorted(losses) or 'нет'}; "
                  f"двусторонний критерий знаков p = {out['paired']['sign_test_p']}.", ""]
    d = RESULTS / "eval"
    name = "compare" + (f"-{a.tag}" if a.tag else "")
    (d / f"{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (d / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
