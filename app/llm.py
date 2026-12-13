"""Клиент LLM: OpenAI-совместимый /chat/completions с потоком (OpenRouter или имитатор)."""
import json
import time
from dataclasses import dataclass, field

import httpx


class LLMError(Exception):
    def __init__(self, code: str, message: str, retryable: bool, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.code, self.retryable, self.status, self.retry_after = code, retryable, status, retry_after


@dataclass
class LLMResult:
    text: str = ""
    tool_calls: list = field(default_factory=list)
    finish_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    tokens_source: str = "provider"
    cost_usd: float | None = None
    cost_source: str = "unavailable"
    ttft_ms: float | None = None       # до первого куска текста этого вызова
    first_chunk_ms: float | None = None  # до первого любого куска потока (в т.ч. tool call)
    duration_ms: float = 0.0
    model: str = ""
    text_emitted: bool = False


def est_tokens(text: str) -> int:
    """Грубая локальная оценка (символы/3). Используется только для бюджета до запроса."""
    return len(text) // 3 + 1


class LLMClient:
    def __init__(self, base_url: str, api_key: str, cfg: dict, timeouts: dict):
        self.base_url, self.api_key, self.cfg = base_url.rstrip("/"), api_key, cfg
        self.is_mock = "openrouter" not in base_url
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(
            connect=timeouts["llm_connect_s"], read=timeouts["llm_chunk_gap_s"], write=10, pool=timeouts["llm_connect_s"]))

    def _headers(self):
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json", "X-Title": "nimbus-support-agent"}

    def params(self) -> dict:
        return {"model": self.cfg["model"], "temperature": self.cfg["temperature"], "max_tokens": self.cfg["max_output_tokens"]}

    async def check(self) -> dict:
        """Бесплатная проверка доступности: у OpenRouter /key проверяет ключ и не тратит токены."""
        if not self.api_key:
            return {"ok": False, "configured": False, "detail": "ключ OPENROUTER_API_KEY не задан"}
        try:
            r = await self.http.get(self.base_url + "/key", headers=self._headers(), timeout=8)
            if r.status_code == 200:
                return {"ok": True, "configured": True, "model": self.cfg["model"], "base_url": self.base_url}
            return {"ok": False, "configured": True, "detail": f"HTTP {r.status_code}"}
        except httpx.HTTPError as e:
            return {"ok": False, "configured": True, "detail": type(e).__name__}

    async def stream(self, messages: list, tools: list, on_text) -> LLMResult:
        """Один вызов без повторов. on_text(delta) вызывается на каждый непустой кусок текста."""
        payload = {**self.params(), "messages": messages, "stream": True, "stream_options": {"include_usage": True},
                   "usage": {"include": True}}
        if tools:
            payload["tools"] = tools
        res = LLMResult(model=self.cfg["model"])
        t0 = time.monotonic()
        calls: dict[int, dict] = {}
        usage = None
        try:
            async with self.http.stream("POST", self.base_url + "/chat/completions", json=payload, headers=self._headers()) as r:
                if r.status_code != 200:
                    body = (await r.aread()).decode("utf-8", "replace")[:300]
                    ra = r.headers.get("retry-after")
                    retryable = r.status_code in (408, 409, 425, 429) or r.status_code >= 500
                    raise LLMError(f"http_{r.status_code}", f"LLM HTTP {r.status_code}: {body}", retryable, r.status_code,
                                   float(ra) if ra and ra.replace(".", "", 1).isdigit() else None)
                done = False
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        e = chunk["error"]
                        code = e.get("code")
                        raise LLMError("stream_error", f"ошибка в потоке: {str(e.get('message'))[:200]}",
                                       not res.text_emitted and (not isinstance(code, int) or code >= 429))
                    if res.first_chunk_ms is None:
                        res.first_chunk_ms = (time.monotonic() - t0) * 1000
                    usage = chunk.get("usage") or usage
                    for ch in chunk.get("choices") or []:
                        delta = ch.get("delta") or {}
                        if delta.get("content"):
                            if res.ttft_ms is None:
                                res.ttft_ms = (time.monotonic() - t0) * 1000
                            res.text += delta["content"]
                            res.text_emitted = True
                            await on_text(delta["content"])
                        for tc in delta.get("tool_calls") or []:
                            slot = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                            slot["id"] = tc.get("id") or slot["id"]
                            fn = tc.get("function") or {}
                            slot["name"] += fn.get("name") or ""
                            slot["arguments"] += fn.get("arguments") or ""
                        if ch.get("finish_reason"):
                            res.finish_reason = ch["finish_reason"]
                if not done and res.finish_reason is None:
                    raise LLMError("stream_truncated", "поток оборвался без завершения", not res.text_emitted)
        except httpx.TimeoutException as e:
            raise LLMError("timeout", f"таймаут LLM ({type(e).__name__})", not res.text_emitted) from e
        except httpx.HTTPError as e:
            raise LLMError("transport", f"сетевая ошибка LLM ({type(e).__name__})", not res.text_emitted) from e
        except json.JSONDecodeError as e:
            raise LLMError("bad_stream", "нечитаемый кусок потока", not res.text_emitted) from e
        res.duration_ms = (time.monotonic() - t0) * 1000
        res.tool_calls = [calls[i] for i in sorted(calls)]
        if usage:
            res.input_tokens = int(usage.get("prompt_tokens") or 0)
            res.output_tokens = int(usage.get("completion_tokens") or 0)
            if usage.get("cost") is not None:
                res.cost_usd, res.cost_source = float(usage["cost"]), "provider"
        else:
            res.tokens_source = "estimated_locally"
            res.input_tokens = est_tokens(json.dumps(messages, ensure_ascii=False))
            res.output_tokens = est_tokens(res.text + json.dumps(res.tool_calls))
        if res.cost_usd is None:
            if self.is_mock:
                res.cost_usd, res.cost_source = 0.0, "mock"
            else:
                p = self.cfg["prices_usd_per_mtok"]
                res.cost_usd = (res.input_tokens * p["input"] + res.output_tokens * p["output"]) / 1e6
                res.cost_source = "estimated_from_config_prices"
        return res

    async def aclose(self):
        await self.http.aclose()
