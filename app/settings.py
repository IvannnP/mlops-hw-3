"""Настройки окружения (env) и версионируемая конфигурация агента (configs/*.yaml)."""
import copy
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(name: str, overrides: dict | None = None) -> dict:
    """common.yaml + <name>.yaml + текст подсказки. Версия = имя + хэш всего, что влияет на поведение."""
    from .tools import tool_schema_version  # тут, чтобы не было циклического импорта

    base = yaml.safe_load((ROOT / "configs/common.yaml").read_text(encoding="utf-8"))
    path = ROOT / f"configs/{name}.yaml"
    if not path.exists():
        raise ValueError(f"нет конфигурации configs/{name}.yaml")
    cfg = deep_merge(base, yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg["name"] = name
    prompt_text = (ROOT / cfg["prompt"]["file"]).read_text(encoding="utf-8")
    cfg["prompt"]["text"] = prompt_text
    cfg["prompt"]["sha"] = hashlib.sha256(prompt_text.encode()).hexdigest()[:12]
    cfg["tool_schema_version"] = tool_schema_version()
    cfg["index_params_version"] = _hash(cfg["index"])[:12]
    hashed = {k: v for k, v in cfg.items() if k not in ("description",)}
    cfg["version"] = f"{name}@{_hash(hashed)[:12]}"
    return cfg


@dataclass
class Settings:
    database_url: str = "postgresql://agent:agent@postgres:5432/agent"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_prefix: str = "nimbus_"
    domain_url: str = "http://domain:8090"
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str = ""
    otlp_endpoint: str = ""
    trace_ui_url: str = ""
    agent_config: str = "baseline"
    admin_token: str = ""
    enable_test_admin: bool = False
    data_dir: str = str(ROOT / "data")
    config_overrides: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.environ.get
        return cls(
            database_url=e("DATABASE_URL", cls.database_url),
            qdrant_url=e("QDRANT_URL", cls.qdrant_url),
            qdrant_prefix=e("QDRANT_PREFIX", cls.qdrant_prefix),
            domain_url=e("DOMAIN_URL", cls.domain_url),
            llm_base_url=e("LLM_BASE_URL", cls.llm_base_url).rstrip("/"),
            llm_api_key=e("LLM_API_KEY", "") or e("OPENROUTER_API_KEY", ""),
            otlp_endpoint=e("OTLP_ENDPOINT", ""),
            trace_ui_url=e("TRACE_UI_URL", ""),
            agent_config=e("AGENT_CONFIG", "baseline"),
            admin_token=e("ADMIN_TOKEN", ""),
            enable_test_admin=e("ENABLE_TEST_ADMIN", "0") == "1",
            data_dir=e("DATA_DIR", str(ROOT / "data")),
            config_overrides=json.loads(e("CONFIG_OVERRIDES", "") or "{}"),
        )
