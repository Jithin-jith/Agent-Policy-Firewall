import json
import logging
import time
import uuid
from collections import deque
from contextvars import ContextVar
from datetime import datetime, timezone
from app.core.security import redact_sensitive_text

trace_id_var: ContextVar[str] = ContextVar("trace_id", default="no-trace")


class RedactingJsonFormatter(logging.Formatter):
    """Structured JSON log formatter with automatic secret/PII redaction."""

    def format(self, record: logging.LogRecord) -> str:
        msg, _ = redact_sensitive_text(record.getMessage())
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "trace_id": trace_id_var.get(),
            "message": msg,
        }
        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            safe_extra = {}
            for k, v in record.extra_data.items():
                if isinstance(v, str):
                    safe_extra[k], _ = redact_sensitive_text(v)
                else:
                    safe_extra[k] = v
            payload["data"] = safe_extra
        return json.dumps(payload)


def configure_logging() -> logging.Logger:
    """Configure root structured logger once."""
    logger = logging.getLogger("agent_policy_firewall")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(RedactingJsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def new_trace_id() -> str:
    """Create a short readable distributed trace ID."""
    return f"tr-{uuid.uuid4().hex[:12]}"


class MetricsCollector:
    """In-memory telemetry store for dashboard & evaluation reporting."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total_runs = 0
        self.markdown_only_violations = 0
        self.firewall_blocked = 0
        self.hitl_pauses = 0
        self.rollbacks_executed = 0
        self.pii_redactions = 0
        self.cache_hits = 0
        self.llm_calls = 0
        self.total_tokens = 0
        self.estimated_cost_usd = 0.0
        self.gate_latencies_ms: deque[float] = deque(maxlen=500)
        self.llm_latencies_ms: deque[float] = deque(maxlen=500)
        self.errors = 0

    def record_gate_latency(self, ms: float) -> None:
        self.gate_latencies_ms.append(round(ms, 3))

    def record_llm_usage(self, tokens: int, latency_ms: float, model: str, cached: bool = False) -> None:
        self.llm_calls += 1
        if cached:
            self.cache_hits += 1
            return
        self.total_tokens += tokens
        self.llm_latencies_ms.append(round(latency_ms, 2))
        rate_per_1m = 0.30 if "flash" in model else 2.50
        self.estimated_cost_usd += (tokens / 1_000_000) * rate_per_1m

    def snapshot(self) -> dict:
        gates = sorted(self.gate_latencies_ms)
        p95_gate = gates[int(0.95 * (len(gates) - 1))] if gates else 0.0
        llms = sorted(self.llm_latencies_ms)
        p95_llm = llms[int(0.95 * (len(llms) - 1))] if llms else 0.0
        return {
            "total_runs": self.total_runs,
            "markdown_only_violations": self.markdown_only_violations,
            "firewall_blocked": self.firewall_blocked,
            "hitl_pauses": self.hitl_pauses,
            "rollbacks_executed": self.rollbacks_executed,
            "pii_redactions": self.pii_redactions,
            "cache_hits": self.cache_hits,
            "llm_calls": self.llm_calls,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "p95_gate_latency_ms": round(p95_gate, 3),
            "p95_llm_latency_ms": round(p95_llm, 2),
            "errors": self.errors,
            "timestamp": time.time(),
        }


metrics = MetricsCollector()
logger = configure_logging()
