"""Трассы: каждый этап запроса — span OpenTelemetry (уходит в Jaeger по OTLP) и одновременно запись
в обычный список, который потом кладётся в PostgreSQL (traces) — оттуда делается экспорт в файл."""
import json
import re
import time
from contextlib import contextmanager

from opentelemetry import trace as ot
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Status, StatusCode

_provider = None
SECRET_RE = re.compile(r"(sk-or-[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{16,}|Bearer\s+[A-Za-z0-9._-]{6,}|tok_[A-Za-z0-9_-]{4,})")


def redact(text: str) -> str:
    return SECRET_RE.sub("[REDACTED]", text)


def setup_tracing(otlp_endpoint: str = "", service_name: str = "nimbus-agent"):
    global _provider
    if _provider is None:
        _provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        if otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            _provider.add_span_processor(BatchSpanProcessor(
                OTLPSpanExporter(endpoint=otlp_endpoint.rstrip("/") + "/v1/traces", timeout=3),
                schedule_delay_millis=1000))
    return _provider


def _attr(v):
    if isinstance(v, (str, bool, int, float)):
        return redact(v)[:8000] if isinstance(v, str) else v
    return redact(json.dumps(v, ensure_ascii=False, default=str))[:8000]


class SpanRec:
    def __init__(self, otel_span, rec):
        self.otel, self.rec = otel_span, rec

    def set(self, **attrs):
        for k, v in attrs.items():
            if v is None:
                continue
            self.rec["attrs"][k] = json.loads(redact(json.dumps(v, ensure_ascii=False, default=str)))
            self.otel.set_attribute(k, _attr(v))

    def fail(self, message: str):
        self.rec["status"] = "error"
        self.rec["error"] = redact(str(message))[:500]
        self.otel.set_status(Status(StatusCode.ERROR, self.rec["error"]))


class Trace:
    """Трасса одного пользовательского запроса. trace_id общий для всех этапов."""

    def __init__(self, name: str, **attrs):
        self.tracer = setup_tracing().get_tracer("nimbus-agent")
        self.spans: list[dict] = []
        self.t0 = time.monotonic()
        self._root_cm = self.tracer.start_as_current_span(name)
        root = self._root_cm.__enter__()
        self.trace_id = format(root.get_span_context().trace_id, "032x")
        self.root = SpanRec(root, self._rec(name, root, None))
        self.root.set(**attrs)

    def _rec(self, name, span, parent):
        rec = {"span_id": format(span.get_span_context().span_id, "016x"), "parent_id": parent, "name": name,
               "start_ms": round((time.monotonic() - self.t0) * 1000, 1), "duration_ms": None,
               "status": "ok", "attrs": {}}
        self.spans.append(rec)
        return rec

    @contextmanager
    def span(self, name: str, **attrs):
        parent = format(ot.get_current_span().get_span_context().span_id, "016x")
        t = time.monotonic()
        with self.tracer.start_as_current_span(name) as s:
            sp = SpanRec(s, self._rec(name, s, parent))
            sp.set(**attrs)
            try:
                yield sp
            except BaseException as e:  # и отмена тоже должна быть видна в трассе
                if sp.rec["status"] == "ok":
                    sp.fail(f"{type(e).__name__}: {e}")
                raise
            finally:
                sp.rec["duration_ms"] = round((time.monotonic() - t) * 1000, 1)

    def finish(self, status: str = "ok", message: str = ""):
        self.root.rec["duration_ms"] = round((time.monotonic() - self.t0) * 1000, 1)
        if status != "ok":
            self.root.fail(message or status)
        try:
            self._root_cm.__exit__(None, None, None)
        except Exception:
            pass
