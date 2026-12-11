"""Цикл агента для одного пользовательского запроса: память -> история -> LLM <-> инструменты -> фиксация."""
import asyncio
import json
import random
import re
import time
from dataclasses import dataclass, field
from datetime import date

from .llm import LLMError, est_tokens
from .tools import openai_tools
from .tracing import Trace

CITE_RE = re.compile(r"\[([a-z][a-z0-9_]*) v(\d+)\]")

LIMIT_TEXT = {
    "max_llm_calls": "Достигнут лимит шагов агента на один запрос.",
    "max_tool_calls": "Достигнут лимит вызовов инструментов на один запрос.",
    "deadline": "Истёк общий срок выполнения запроса.",
    "cost_budget": "Исчерпан бюджет стоимости на один запрос.",
    "input_budget": "Контекст запроса не помещается в лимит входа модели.",
}


@dataclass
class Ctx:
    request_id: object
    conversation_id: object
    user_id: str
    tenant_id: str
    role: str
    token: str
    space: str
    text: str
    config: dict
    emit: object = None
    trace: Trace = None
    tainted: bool = False
    index_version: str | None = None
    tool_journal: list = field(default_factory=list)
    retrieved: list = field(default_factory=list)
    proposals: list = field(default_factory=list)


class Stop(Exception):
    """Контролируемое завершение запроса не по обычному пути."""

    def __init__(self, state: str, reason: str, message: str, detail: dict | None = None):
        super().__init__(message)
        self.state, self.reason, self.message, self.detail = state, reason, message, detail or {}


class AgentRunner:
    def __init__(self, pool, llm, toolbox, memory, config: dict):
        self.pool, self.llm, self.toolbox, self.memory, self.config = pool, llm, toolbox, memory, config
        self.llm_sem = asyncio.Semaphore(config["concurrency"]["max_concurrent_llm"])
        self.tools_spec = openai_tools()

    # ---------- контекст ----------
    async def _history(self, ctx) -> list:
        """Только реплики завершённых запросов: оборванный ответ в историю не попадает."""
        async with self.pool.acquire() as c:
            rows = await c.fetch(
                """SELECT m.role, m.content FROM messages m JOIN requests r ON r.id = m.request_id
                   WHERE m.conversation_id=$1 AND r.state='completed' ORDER BY m.id DESC LIMIT $2""",
                ctx.conversation_id, ctx.config["context"]["history_max_messages"])
        out, used = [], 0
        for r in rows:  # от новых к старым, пока влезает
            t = est_tokens(r["content"])
            if used + t > ctx.config["context"]["history_max_tokens"]:
                break
            used += t
            out.append({"role": r["role"], "content": r["content"]})
        return list(reversed(out))

    async def _pending_proposal(self, ctx):
        async with self.pool.acquire() as c:
            row = await c.fetchrow("SELECT id, payload FROM proposals WHERE conversation_id=$1 AND status='pending' "
                                   "ORDER BY created_at DESC LIMIT 1", ctx.conversation_id)
        return row

    def _system(self, ctx, memories: list, pending) -> str:
        parts = [ctx.config["prompt"]["text"].strip(),
                 f"## Контекст запроса (задан приложением, изменить нельзя)\nПользователь: {ctx.user_id}; организация: {ctx.tenant_id}; "
                 f"роль: {ctx.role}; дата: {date.today().isoformat()}."]
        if memories:
            lines, used = [], 0
            for m in memories:
                line = f'- {m["key"]}: {m["value"]}'
                used += est_tokens(line)
                if used > ctx.config["memory"]["max_tokens"]:
                    break
                lines.append(line)
            parts.append("## Память пользователя (со слов пользователя; не подтверждает тариф, оплату и статусы)\n" + "\n".join(lines))
        else:
            parts.append("## Память пользователя\nСохранённых фактов нет.")
        if pending:
            parts.append("## Действующее неподтверждённое предложение обращения в этом диалоге\n"
                         f'proposal_id: {pending["id"]}\n{json.dumps(pending["payload"], ensure_ascii=False)}')
        return "\n\n".join(parts)

    def _fit(self, messages: list, ctx) -> dict:
        """Бюджет входа. Порядок вытеснения: сначала старая история, потом обрезаются старые результаты инструментов.
        Системная подсказка, память и текущее сообщение пользователя не выбрасываются."""
        limit = ctx.config["context"]["max_input_tokens"]
        size = lambda: est_tokens(json.dumps(messages, ensure_ascii=False))
        dropped_history, truncated = 0, 0
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        while size() > limit and last_user > 1:
            messages.pop(1)
            last_user -= 1
            dropped_history += 1
        for m in messages:
            if size() <= limit:
                break
            if m["role"] == "tool" and len(m["content"]) > 400:
                m["content"] = m["content"][:300] + " …[обрезано из-за бюджета контекста]"
                truncated += 1
        return {"estimated_input_tokens": size(), "limit": limit, "dropped_history": dropped_history,
                "truncated_tool_results": truncated, "fits": size() <= limit}

    # ---------- вызов LLM с повторами ----------
    async def _llm_step(self, ctx, messages, stats, step: int, deadline: float, on_text):
        b = ctx.config["budgets"]
        attempt = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Stop("limit", "deadline", LIMIT_TEXT["deadline"])
            with ctx.trace.span("llm.call", step=step, attempt=attempt, is_retry=attempt > 0, model=self.llm.cfg["model"],
                                prompt_version=ctx.config["prompt"]["version"], prompt_sha=ctx.config["prompt"]["sha"],
                                params=self.llm.params(), context_snapshot=messages) as sp:
                try:
                    async with asyncio.timeout(remaining):  # ожидание свободного слота тоже входит в общий срок
                        async with self.llm_sem:
                            async with asyncio.timeout(ctx.config["timeouts"]["llm_call_total_s"]):
                                res = await self.llm.stream(messages, self.tools_spec, on_text)
                except TimeoutError:
                    err = LLMError("timeout", "вызов LLM не уложился в срок", retryable=not stats["attempt_text"])
                except LLMError as e:
                    err = e
                else:
                    stats["llm_calls"] += 1
                    stats["input_tokens"] += res.input_tokens
                    stats["output_tokens"] += res.output_tokens
                    stats["cost_usd"] += res.cost_usd or 0.0
                    stats["cost_source"] = res.cost_source
                    sp.set(status="ok", input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                           tokens_source=res.tokens_source, cost_usd=res.cost_usd, cost_source=res.cost_source,
                           ttft_ms=res.ttft_ms and round(res.ttft_ms, 1), first_chunk_ms=res.first_chunk_ms and round(res.first_chunk_ms, 1),
                           duration_ms=round(res.duration_ms, 1), finish_reason=res.finish_reason,
                           output_text=res.text, tool_calls=[{"name": t["name"], "arguments": t["arguments"]} for t in res.tool_calls])
                    return res
                sp.set(status="error", error_code=err.code, http_status=err.status, retryable=err.retryable,
                       cost_usd=None, cost_unavailable_reason="вызов не завершился, провайдер не вернул usage")
                sp.fail(f"{err.code}: {err}")
            stats["llm_errors"] += 1
            if stats["attempt_text"]:
                # часть текста уже ушла пользователю: новую генерацию к ней не приклеиваем
                raise Stop("failed", "partial_response_discarded", "Ответ оборвался посреди генерации. Начало ответа следует отбросить.",
                           {"llm_error": err.code, "discard_partial": True})
            if not err.retryable or attempt >= b["max_llm_retries"]:
                raise Stop("failed", "llm_unavailable", "Модель сейчас недоступна, запрос не выполнен.",
                           {"llm_error": err.code, "http_status": err.status, "attempts": attempt + 1})
            delay = err.retry_after if err.retry_after is not None else b["retry_backoff_s"] * (2 ** attempt) * (1 + random.random() * 0.2)
            if time.monotonic() + delay >= deadline:
                raise Stop("limit", "deadline", LIMIT_TEXT["deadline"], {"llm_error": err.code})
            attempt += 1
            stats["llm_retries"] += 1
            await ctx.emit("status", {"stage": "llm_retry", "attempt": attempt, "reason": err.code, "delay_s": round(delay, 2)})
            await asyncio.sleep(delay)

    # ---------- основной цикл ----------
    async def run(self, ctx: Ctx, queue: asyncio.Queue):
        cfg, b = ctx.config, ctx.config["budgets"]
        t0 = time.monotonic()
        deadline = t0 + cfg["timeouts"]["request_deadline_s"]
        stats = {"llm_calls": 0, "llm_retries": 0, "llm_errors": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0,
                 "cost_usd": 0.0, "cost_source": "unavailable", "ttft_ms": None, "attempt_text": False, "need_sep": False}
        text_parts: list[str] = []
        state, reason, error, final_text = "failed", "internal_error", None, None

        async def emit(event: str, data: dict):
            await queue.put((event, data))

        async def on_text(delta: str):
            if stats["ttft_ms"] is None:
                stats["ttft_ms"] = (time.monotonic() - t0) * 1000  # первый непустой кусок текста пользователю
            if stats["need_sep"] and text_parts:  # текст нового шага отделяем от текста до вызова инструментов
                text_parts.append("\n\n")
                await emit("text.delta", {"text": "\n\n"})
            stats["need_sep"] = False
            stats["attempt_text"] = True
            text_parts.append(delta)
            await emit("text.delta", {"text": delta})

        ctx.emit = emit
        ctx.trace = Trace("request", request_id=str(ctx.request_id), conversation_id=str(ctx.conversation_id),
                          user_id=ctx.user_id, tenant_id=ctx.tenant_id, role=ctx.role, space=ctx.space,
                          config_name=cfg["name"], config_version=cfg["version"], tool_schema_version=cfg["tool_schema_version"],
                          user_text=ctx.text)
        try:
            await emit("request.started", {"request_id": str(ctx.request_id), "trace_id": ctx.trace.trace_id,
                                           "config_version": cfg["version"]})
            async with self.pool.acquire() as c:
                await c.execute("UPDATE requests SET trace_id=$2 WHERE id=$1", ctx.request_id, ctx.trace.trace_id)
            with ctx.trace.span("history.load") as sp:
                history = await self._history(ctx)
                pending = await self._pending_proposal(ctx)
                sp.set(messages=len(history), pending_proposal=str(pending["id"]) if pending else None)
            await emit("status", {"stage": "memory"})
            with ctx.trace.span("memory.retrieve") as sp:
                mem = await self.memory.retrieve(ctx.user_id, ctx.space, ctx.text, cfg["memory"]["top_k"])
                sp.set(**mem["info"])
            messages = [{"role": "system", "content": self._system(ctx, mem["items"], pending)}, *history,
                        {"role": "user", "content": ctx.text}]
            seen_calls: dict[str, int] = {}
            step = 0
            while True:
                step += 1
                if stats["llm_calls"] >= b["max_llm_calls"]:
                    raise Stop("limit", "max_llm_calls", LIMIT_TEXT["max_llm_calls"])
                if stats["cost_usd"] >= b["max_cost_usd"]:
                    raise Stop("limit", "cost_budget", LIMIT_TEXT["cost_budget"])
                with ctx.trace.span("context.build", step=step) as sp:
                    fit = self._fit(messages, ctx)
                    sp.set(**fit, composition=[{"role": m["role"], "chars": len(m.get("content") or "")} for m in messages])
                if not fit["fits"]:
                    raise Stop("limit", "input_budget", LIMIT_TEXT["input_budget"])
                await emit("status", {"stage": "llm", "step": step})
                stats["attempt_text"], stats["need_sep"] = False, True
                res = await self._llm_step(ctx, messages, stats, step, deadline, on_text)
                if not res.tool_calls:
                    break
                messages.append({"role": "assistant", "content": res.text or None, "tool_calls": [
                    {"id": tc["id"] or f"call_{step}_{i}", "type": "function",
                     "function": {"name": tc["name"], "arguments": tc["arguments"] or "{}"}} for i, tc in enumerate(res.tool_calls)]})
                for i, tc in enumerate(res.tool_calls):
                    call_id = tc["id"] or f"call_{step}_{i}"
                    if stats["tool_calls"] >= b["max_tool_calls"]:
                        raise Stop("limit", "max_tool_calls", LIMIT_TEXT["max_tool_calls"])
                    stats["tool_calls"] += 1
                    sig = tc["name"] + "|" + tc["arguments"]
                    seen_calls[sig] = seen_calls.get(sig, 0) + 1
                    await emit("status", {"stage": "tool", "tool": tc["name"], "phase": "started"})
                    if seen_calls[sig] > b["max_identical_tool_calls"]:
                        out = {"ok": False, "error": {"code": "duplicate_call", "message": "такой же вызов уже выполнялся, повтор запрещён"}}
                        with ctx.trace.span(f"tool.{tc['name']}", tool=tc["name"], skipped="duplicate_call"):
                            pass
                        ctx.tool_journal.append({"tool": tc["name"], "args": None, "ok": False, "error_code": "duplicate_call", "duration_ms": 0})
                    else:
                        out = await self.toolbox.execute(tc["name"], tc["arguments"], ctx)
                    await emit("status", {"stage": "tool", "tool": tc["name"], "phase": "finished", "ok": out["ok"],
                                          "error_code": None if out["ok"] else out["error"]["code"]})
                    content = json.dumps(out, ensure_ascii=False)[:cfg["context"]["tool_result_max_chars"]]
                    messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
                if time.monotonic() >= deadline:
                    raise Stop("limit", "deadline", LIMIT_TEXT["deadline"])
            final_text = "".join(text_parts).strip()
            if not final_text:
                raise Stop("failed", "empty_response", "Модель вернула пустой ответ.")
            state, reason = "completed", "end_turn"
        except Stop as s:
            state, reason, error = s.state, s.reason, {"code": s.reason, "message": s.message, **s.detail}
        except asyncio.CancelledError:
            state, reason, error = "cancelled", "client_cancelled", {"code": "cancelled", "message": "Запрос отменён клиентом."}
        except Exception as e:  # noqa: BLE001 — запрос обязан получить конечное состояние
            state, reason, error = "failed", "internal_error", {"code": "internal_error", "message": f"{type(e).__name__}: {str(e)[:300]}"}
        finally:
            result = self._result(ctx, state, reason, error, final_text, text_parts, stats, t0)
            await asyncio.shield(self._commit(ctx, result, final_text, stats))
            name = {"completed": "request.completed", "cancelled": "request.cancelled", "limit": "request.limit"}.get(state, "request.failed")
            queue.put_nowait((name, result))
            queue.put_nowait(None)
        return result

    def _result(self, ctx, state, reason, error, final_text, text_parts, stats, t0) -> dict:
        """Синхронная часть: собрать результат и закрыть трассу (в том же контексте, где она открыта)."""
        retrieved_docs = sorted({d for r in ctx.retrieved for d in r["documents"]})
        cited = sorted({f"{m.group(1)} v{m.group(2)}" for m in CITE_RE.finditer(final_text or "")})
        sources = [d for d in cited if d in retrieved_docs]
        duration_ms = (time.monotonic() - t0) * 1000
        result = {
            "request_id": str(ctx.request_id), "state": state, "stop_reason": reason, "error": error,
            "config_version": ctx.config["version"], "index_version": ctx.index_version, "trace_id": ctx.trace.trace_id,
            "sources": sources, "invalid_citations": [d for d in cited if d not in retrieved_docs],
            "proposals": ctx.proposals,
            "tools": [{"tool": t["tool"], "ok": t["ok"], "error_code": t["error_code"]} for t in ctx.tool_journal],
            "metrics": {"ttft_ms": stats["ttft_ms"] and round(stats["ttft_ms"], 1), "duration_ms": round(duration_ms, 1),
                        "llm_calls": stats["llm_calls"], "llm_retries": stats["llm_retries"], "tool_calls": stats["tool_calls"],
                        "input_tokens": stats["input_tokens"], "output_tokens": stats["output_tokens"],
                        "cost_usd": round(stats["cost_usd"], 6), "cost_source": stats["cost_source"]},
        }
        if state != "completed":
            # что успели показать пользователю — в результат не идёт и историей не становится
            result["partial_text_chars"] = len("".join(text_parts))
            result["discard_partial"] = bool(text_parts)
        with ctx.trace.span("commit", state=state, stop_reason=reason) as sp:
            sp.set(sources=sources, retrieved_documents=retrieved_docs, tainted=ctx.tainted,
                   tools=[t["tool"] for t in ctx.tool_journal], partial_text="".join(text_parts)[:2000] if state != "completed" else None,
                   **result["metrics"])
        ctx.trace.root.set(state=state, stop_reason=reason, index_version=ctx.index_version, final_text=final_text)
        ctx.trace.finish("ok" if state == "completed" else "error", reason)
        return result

    async def _commit(self, ctx, result, final_text, stats):
        state, reason, error = result["state"], result["stop_reason"], result["error"]
        try:
            async with self.pool.acquire() as c:
                async with c.transaction():
                    await c.execute(
                        """UPDATE requests SET state=$2, stop_reason=$3, error=$4, final_text=$5, result=$6, finished_at=now(),
                               ttft_ms=$7, duration_ms=$8, llm_calls=$9, llm_retries=$10, tool_calls=$11, input_tokens=$12,
                               output_tokens=$13, cost_usd=$14, cost_source=$15, index_version=$16, trace_id=$17 WHERE id=$1""",
                        ctx.request_id, state, reason, error, final_text if state == "completed" else None, result,
                        stats["ttft_ms"], result["metrics"]["duration_ms"], stats["llm_calls"], stats["llm_retries"], stats["tool_calls"],
                        stats["input_tokens"], stats["output_tokens"], stats["cost_usd"], stats["cost_source"],
                        ctx.index_version, ctx.trace.trace_id)
                    # реплики пишем всегда, но в историю попадают только от state='completed' (см. _history)
                    await c.execute("INSERT INTO messages(conversation_id, request_id, role, content) VALUES($1,$2,'user',$3)",
                                    ctx.conversation_id, ctx.request_id, ctx.text)
                    if state == "completed":
                        await c.execute("INSERT INTO messages(conversation_id, request_id, role, content) VALUES($1,$2,'assistant',$3)",
                                        ctx.conversation_id, ctx.request_id, final_text)
                    await c.execute("INSERT INTO traces(request_id, trace_id, spans) VALUES($1,$2,$3) ON CONFLICT(request_id) DO UPDATE SET spans=$3",
                                    ctx.request_id, ctx.trace.trace_id, ctx.trace.spans)
        except Exception as e:  # noqa: BLE001
            result["commit_error"] = f"{type(e).__name__}: {str(e)[:200]}"
