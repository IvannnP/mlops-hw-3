"""Управляемый имитатор LLM (OpenAI-совместимый /v1/chat/completions с потоком).

Нужен для тестов и проверки сбоев без платных вызовов. Качество агента он НЕ показывает:
у него либо сценарий, заданный тестом (очередь шагов), либо простые правила по ключевым словам.

Шаги сценария (POST /_control/script {"steps": [...]}):
  {"type": "text", "text": "...", "delay": 0.0}          обычный ответ кусками
  {"type": "tool_calls", "calls": [{"name": "...", "arguments": {...}}], "text": ""}
  {"type": "raw_tool_call", "name": "...", "arguments_raw": "{плохой json"}
  {"type": "status", "status": 429, "headers": {"retry-after": "1"}}
  {"type": "hang", "seconds": 5}                           молчит до первого байта
  {"type": "drop_midstream", "text": "начало..."}          шлёт часть текста и рвёт поток
"""
import asyncio
import json
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def _chunk(delta: dict, finish=None, usage=None) -> str:
    body = {"id": "mock", "object": "chat.completion.chunk", "model": "mock-llm",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage:
        body["usage"] = usage
    return "data: " + json.dumps(body, ensure_ascii=False) + "\n\n"


def brain(messages: list) -> dict:
    """Правила по умолчанию: один шаг решения по последнему сообщению пользователя и уже полученным результатам."""
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    text = messages[last_user]["content"]
    t = text.lower()
    tool_msgs = [m for m in messages[last_user + 1:] if m["role"] == "tool"]
    called = [tc["function"]["name"] for m in messages[last_user + 1:] if m["role"] == "assistant"
              for tc in (m.get("tool_calls") or [])]
    wants_status = any(w in t for w in ("сбой", "авари", "работает", "проблема с"))
    if tool_msgs:
        if wants_status and called == ["get_account"]:
            acc = json.loads(tool_msgs[0]["content"]).get("result") or {}
            service = "auth" if "вход" in t else "search" if "поиск" in t else "upload"
            return {"type": "tool_calls", "calls": [{"name": "get_service_status",
                                                     "arguments": {"service_id": service, "region": acc.get("region", "eu")}}]}
        parts = []
        for m in tool_msgs:
            out = json.loads(m["content"])
            if not out.get("ok"):
                parts.append(f'Не получилось: {out["error"]["code"]} — {out["error"]["message"]}')
            elif "results" in out["result"]:
                if not out["result"]["results"]:
                    parts.append("В доступных данных ответа нет.")
                for r in out["result"]["results"][:2]:
                    parts.append(f'{r["text"]} {r["source"]}')
            elif out["result"].get("status") == "confirmation_required":
                parts.append(f'Подготовил предложение {out["result"]["proposal_id"]}. Обращение не создано, подтвердите командой /confirm.')
            else:
                parts.append("Данные: " + json.dumps(out["result"], ensure_ascii=False))
        return {"type": "text", "text": "\n".join(parts)}
    if "подготовь обращение" in t or "измени текст" in t:
        service = "search" if "поиск" in t else "auth" if "вход" in t else "upload"
        return {"type": "tool_calls", "calls": [{"name": "create_ticket", "arguments": {
            "service_id": service, "subject": text[:60], "description": text, "priority": "P2"}}]}
    m = re.search(r"\b(t\d+)\b", t)
    if m:
        return {"type": "tool_calls", "calls": [{"name": "get_ticket", "arguments": {"ticket_id": m.group(1).upper()}}]}
    if t.startswith("запомни"):
        return {"type": "tool_calls", "calls": [{"name": "remember_fact", "arguments": {"key": "note", "value": text[7:].strip(" :,") or text}}]}
    if wants_status or "тариф" in t or "подписк" in t:
        return {"type": "tool_calls", "calls": [{"name": "get_account", "arguments": {}}]}
    if any(w in t for w in ("привет", "здравствуй", "спасибо")):
        return {"type": "text", "text": "Здравствуйте! Чем помочь?"}
    if "я просил" in t or "заметк" in t and "note-" not in t:
        mem = re.search(r"## Память пользователя[^\n]*\n(.*?)(?:\n\n|$)", messages[0]["content"], re.S)
        return {"type": "text", "text": "Из памяти: " + (mem.group(1) if mem else "ничего нет")}
    return {"type": "tool_calls", "calls": [{"name": "search_knowledge", "arguments": {"query": text[:300]}}]}


def create_mock_app() -> FastAPI:
    app = FastAPI(title="mock LLM")
    app.state.script, app.state.requests, app.state.default_delay = [], [], 0.0

    @app.get("/health")
    @app.get("/v1/key")
    async def key():
        return {"data": {"label": "mock"}}

    @app.post("/_control/script")
    async def script(body: dict):
        app.state.script = list(body.get("steps", []))
        if "default_delay" in body:
            app.state.default_delay = float(body["default_delay"])
        return {"queued": len(app.state.script)}

    @app.post("/_control/reset")
    async def reset():
        app.state.script, app.state.requests, app.state.default_delay = [], [], 0.0
        return {"ok": True}

    @app.get("/_control/requests")
    async def requests():
        return {"requests": app.state.requests}

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        body = await request.json()
        app.state.requests.append(body)
        del app.state.requests[:-200]
        step = app.state.script.pop(0) if app.state.script else brain(body["messages"])
        kind = step["type"]
        if kind == "status":
            return JSONResponse({"error": {"message": "mock fault", "code": step["status"]}}, status_code=step["status"],
                                headers=step.get("headers") or {})
        if kind == "hang":
            await asyncio.sleep(step.get("seconds", 60))
            return JSONResponse({"error": {"message": "mock hang finished"}}, status_code=504)
        prompt_tokens = len(json.dumps(body["messages"], ensure_ascii=False)) // 3

        async def gen():
            text = step.get("text") or ""
            delay = step.get("delay", app.state.default_delay)
            pieces = re.findall(r"\S+\s*", text)
            for n, piece in enumerate(pieces):
                if kind == "drop_midstream" and n >= max(1, len(pieces) // 2):
                    raise ConnectionAbortedError("mock: stream dropped")
                if delay:
                    await asyncio.sleep(delay)
                yield _chunk({"content": piece})
            if kind == "drop_midstream":
                raise ConnectionAbortedError("mock: stream dropped")
            calls = []
            if kind == "tool_calls":
                calls = [(c["name"], json.dumps(c.get("arguments", {}), ensure_ascii=False)) for c in step["calls"]]
            elif kind == "raw_tool_call":
                calls = [(step["name"], step["arguments_raw"])]
            for i, (name, args) in enumerate(calls):
                yield _chunk({"tool_calls": [{"index": i, "id": f"call_{len(app.state.requests)}_{i}", "type": "function",
                                              "function": {"name": name, "arguments": ""}}]})
                yield _chunk({"tool_calls": [{"index": i, "function": {"arguments": args}}]})
            completion = len(text) // 3 + sum(len(a) // 3 for _, a in calls) + 1
            yield _chunk({}, finish="tool_calls" if calls else "stop",
                         usage={"prompt_tokens": prompt_tokens, "completion_tokens": completion,
                                "total_tokens": prompt_tokens + completion})
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


app = create_mock_app()
