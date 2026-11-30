import re
import time
from collections import defaultdict, deque
from typing import Iterable
from fastapi import Header, HTTPException, status
from pydantic import BaseModel
from app.core.config import get_settings


PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CARD]"),
    ("API_KEY", re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,})\b"), "[REDACTED_SECRET]"),
    ("AWS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
]

ROLE_PERMISSIONS: dict[str, set[str]] = {
    "viewer": {"read"},
    "operator": {"read", "run", "lint"},
    "admin": {"read", "run", "lint", "approve", "rollback", "reset", "admin"},
}


class Principal(BaseModel):
    """Authenticated caller identity with role and tenant isolation."""

    role: str = "admin"
    tenant_id: str = "default"
    key_id: str = "anonymous"


def redact_sensitive_text(text: str) -> tuple[str, list[str]]:
    """Redact PII and credentials from text, returning (redacted_text, found_types)."""
    if not text:
        return text, []
    found: list[str] = []
    out = text
    for label, pattern, replacement in PII_PATTERNS:
        if pattern.search(out):
            found.append(label)
            out = pattern.sub(replacement, out)
    return out, found


def _parse_api_keys(raw: str) -> dict[str, Principal]:
    mapping: dict[str, Principal] = {}
    for entry in raw.split(","):
        parts = [p.strip() for p in entry.split(":")]
        if len(parts) >= 2 and parts[1]:
            role = parts[0]
            key = parts[1]
            tenant = parts[2] if len(parts) >= 3 and parts[2] else "default"
            mapping[key] = Principal(role=role, tenant_id=tenant, key_id=f"{role}:{tenant}")
    return mapping


async def get_principal(
    x_api_key: str | None = Header(default=None),
    x_tenant_id: str | None = Header(default=None),
) -> Principal:
    """Resolve caller RBAC principal; allows local demo usage when ENABLE_AUTH=false."""
    settings = get_settings()
    if not settings.enable_auth and not x_api_key:
        return Principal(role="admin", tenant_id=x_tenant_id or "default", key_id="local-demo-admin")
    keys = _parse_api_keys(settings.api_keys)
    principal = keys.get(x_api_key or "")
    if not principal:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing X-API-Key")
    if x_tenant_id and x_tenant_id != principal.tenant_id and principal.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cross-tenant access denied")
    return principal


def require_permissions(principal: Principal, required: Iterable[str]) -> None:
    """Enforce RBAC permissions outside the agent."""
    allowed = ROLE_PERMISSIONS.get(principal.role, set())
    missing = set(required) - allowed
    if missing:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Role '{principal.role}' lacks permissions: {sorted(missing)}",
        )


class SlidingWindowRateLimiter:
    """Simple per-tenant sliding-window rate limiter."""

    def __init__(self, limit_per_minute: int = 120) -> None:
        self.limit = limit_per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        bucket = self._hits[key]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= self.limit:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Rate limit exceeded")
        bucket.append(now)
