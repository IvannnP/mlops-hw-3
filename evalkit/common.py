"""Общее для оценки/нагрузки: клиент API, чтение SSE, пути, служебные вызовы стенда."""
import json
import os
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
APP_URL = os.environ.get("APP_URL", "http://localhost:8080")
DOMAIN_URL = os.environ.get("DOMAIN_URL", "http://localhost:8090")
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
ADMIN = {"X-Admin-Token": ADMIN_TOKEN}


def token(user_id: str) -> str:
    t = os.environ.get("TOKEN_" + user_id.upper())
    if not t:
        raise SystemExit(f"нет TOKEN_{user_id.upper()} в окружении")
    return t


def headers(user_id: str, space: str) -> dict:
    return {"Authorization": f"Bearer {token(user_id)}", "X-Test-Space": space}


def read_jsonl(path) -> list:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def health() -> dict:
    return httpx.get(APP_URL + "/health", timeout=30).json()


def wait_app(timeout: float = 90.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = httpx.get(APP_URL + "/health", timeout=10)
            if r.status_code == 200:
                return r.json()
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise SystemExit("приложение не поднялось")


def require_config(name: str) -> dict:
    h = wait_app()
    if h["config_name"] != name:
        raise SystemExit(f"активна конфигурация {h['config_name']}, а нужна {name}: сделайте make switch CONFIG={name}")
    if not h["llm"]["ok"]:
        raise SystemExit(f"LLM недоступна: {h['llm']} — проверьте OPENROUTER_API_KEY в .env")
    return h


async def send_message(http: httpx.AsyncClient, user_id: str, space: str, conversation_id: str, text: str,
                       idempotency_key: str | None = None) -> dict:
    """Отправляет сообщение, читает SSE. TTFT меряется на клиенте по первому text.delta (служебные события не считаются)."""
    t0 = time.monotonic()
    out = {"http_status": None, "events": [], "text": "", "client_ttft_ms": None, "final_event": None, "final": None}
    h = {**headers(user_id, space), **({"Idempotency-Key": idempotency_key} if idempotency_key else {})}
    try:
        async with http.stream("POST", f"{APP_URL}/v1/conversations/{conversation_id}/messages", json={"text": text}, headers=h) as r:
            out["http_status"] = r.status_code
            if r.status_code != 200:
                out["error"] = json.loads(await r.aread()).get("error")
            else:
                event = None
                async for line in r.aiter_lines():
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:") and event:
                        data = json.loads(line[5:])
                        out["events"].append(event)
                        if event == "text.delta":
                            if out["client_ttft_ms"] is None and data["text"].strip():
                                out["client_ttft_ms"] = round((time.monotonic() - t0) * 1000, 1)
                            out["text"] += data["text"]
                        elif event.startswith("request.") and event != "request.started":
                            out["final_event"], out["final"] = event, data
                        event = None
    except httpx.HTTPError as e:
        out["error"] = {"code": "client_transport", "message": type(e).__name__}
    out["client_total_ms"] = round((time.monotonic() - t0) * 1000, 1)
    return out


def percentile(values: list, p: float):
    """Перцентиль с линейной интерполяцией; None, если значений нет."""
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 1)
