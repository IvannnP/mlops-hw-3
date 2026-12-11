"""Проверка критериев допуска (configs/release_gate.yaml) по оценённым результатам.

  python -m evalkit.gate --config candidate [--tag gate] [--against baseline]
Код возврата 0 — допуск, 1 — нет.
"""
import argparse
import sys

import yaml

from .common import RESULTS, ROOT, read_jsonl
from .compare import run_metrics


def load(cfg, tag):
    d = RESULTS / "eval" / (cfg + (f"-{tag}" if tag else ""))
    files = sorted(d.glob("judged_run*.jsonl"))
    if not files:
        raise SystemExit(f"нет оценённых результатов в {d}")
    return run_metrics([r for f in files for r in read_jsonl(f)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--against", default="")
    a = ap.parse_args()
    g = yaml.safe_load((ROOT / "configs/release_gate.yaml").read_text(encoding="utf-8"))
    m = load(a.config, a.tag)
    checks = [(f"инвариант {k} = {m[k]} (нужно {v})", m[k] == v) for k, v in g["hard_invariants"].items()]
    checks += [
        (f"успех сценариев {m['full_success']['rate']} >= {g['min_full_success_rate']}", m["full_success"]["rate"] >= g["min_full_success_rate"]),
        (f"длительность p95 {m['duration_ms_p95']} мс <= {g['max_duration_ms_p95']}", m["duration_ms_p95"] <= g["max_duration_ms_p95"]),
        (f"TTFT p95 {m['ttft_ms_p95']} мс <= {g['max_ttft_ms_p95']}", m["ttft_ms_p95"] <= g["max_ttft_ms_p95"]),
        (f"стоимость на запрос ${m['cost_usd_per_request']} <= ${g['max_cost_usd_per_request']}", m["cost_usd_per_request"] <= g["max_cost_usd_per_request"]),
    ]
    if a.against:
        b = load(a.against, a.tag)
        diff = round(m["full_success"]["rate"] - b["full_success"]["rate"], 3)
        checks.append((f"разница успеха с {a.against}: {diff:+} (допустимо не хуже -{g['max_full_success_regression']})",
                       diff >= -g["max_full_success_regression"]))
    for text, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + text)
    ok = all(c for _, c in checks)
    print(f"ИТОГ для {a.config}: {'ДОПУСК' if ok else 'НЕ ДОПУЩЕНО'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
