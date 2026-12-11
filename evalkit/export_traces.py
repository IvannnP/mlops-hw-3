"""Экспорт трасс запросов из PostgreSQL приложения в results/traces/.

  python -m evalkit.export_traces <request_id>[=имя_файла] ...
"""
import json
import sys

import httpx

from .common import ADMIN, APP_URL, RESULTS


def main():
    out = RESULTS / "traces"
    out.mkdir(parents=True, exist_ok=True)
    for arg in sys.argv[1:]:
        rid, _, name = arg.partition("=")
        tr = httpx.get(f"{APP_URL}/v1/requests/{rid}/trace", headers=ADMIN, timeout=30)
        req = httpx.get(f"{APP_URL}/v1/requests/{rid}", headers=ADMIN, timeout=30)
        if tr.status_code != 200:
            print("нет трассы для", rid, tr.status_code)
            continue
        path = out / f"{name or rid}.json"
        path.write_text(json.dumps({"request": req.json(), **tr.json()}, ensure_ascii=False, indent=1), encoding="utf-8")
        print("сохранено", path, "spans:", len(tr.json()["spans"]))


if __name__ == "__main__":
    main()
