import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Protocol
from app.core.config import Settings
from app.core.observability import logger, metrics
from app.core.resilience import CircuitBreaker, retry_with_backoff
from app.db.database import FirewallDatabase
from app.schemas.models import ToolCallProposal


class LLMProvider(Protocol):
    """Swappable LLM adapter interface."""

    async def generate(self, prompt: str, *, complexity: str = "fast", system: str = "") -> tuple[str, str, int]:
        ...


@dataclass
class LLMToolTurnResult:
    """Result of a single non-auto-executing Gemini tool-calling turn."""

    tool_calls: list[ToolCallProposal] = field(default_factory=list)
    text: str = ""
    model_used: str = "offline-simulator"
    tokens_used: int = 0
    raw_model_content: Any = None


class GeminiRouter:
    """Gemini router with manual MCP tool calling, semantic cache, and offline fallback."""

    def __init__(self, settings: Settings, db: FirewallDatabase) -> None:
        self.settings = settings
        self.db = db
        self.breaker = CircuitBreaker("gemini_api", failure_threshold=3, recovery_seconds=30.0)
        self._client = None
        if settings.gemini_api_key.strip():
            try:
                from google import genai  # type: ignore

                self._client = genai.Client(api_key=settings.gemini_api_key.strip())
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Could not initialize google-genai client, using offline fallback: {exc}")

    @property
    def live_tool_calling_enabled(self) -> bool:
        return bool(self._client and self.settings.use_llm_tool_calling and not self.breaker.is_open)

    async def generate_tool_turn(
        self,
        contents: list[Any],
        tools_schema: list[dict[str, Any]],
        *,
        system: str = "",
        complexity: str = "fast",
    ) -> LLMToolTurnResult | None:
        """Ask Gemini for the next tool call(s) or final text with automatic execution disabled."""
        if not self.live_tool_calling_enabled:
            return None

        from google.genai import types  # type: ignore

        declarations = [
            types.FunctionDeclaration(
                name=t["name"],
                description=t.get("description", ""),
                parameters_json_schema=t.get("input_schema", {"type": "object", "properties": {}}),
            )
            for t in tools_schema
        ]
        tool_cfg = types.Tool(function_declarations=declarations) if declarations else None
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            temperature=0.0,
            tools=[tool_cfg] if tool_cfg else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        models_to_try = (
            [self.settings.gemini_pro_model, self.settings.gemini_fast_model]
            if complexity == "pro"
            else [self.settings.gemini_fast_model]
        )

        for model_name in models_to_try:
            t0 = time.perf_counter()
            try:
                resp = await retry_with_backoff(
                    lambda m=model_name: self._client.aio.models.generate_content(
                        model=m,
                        contents=contents,
                        config=config,
                    ),
                    retries=1,
                    base_delay=0.3,
                    timeout_seconds=self.settings.llm_timeout_seconds,
                )
                latency_ms = (time.perf_counter() - t0) * 1000
                raw_content = None
                candidates = getattr(resp, "candidates", None) or []
                if candidates:
                    raw_content = getattr(candidates[0], "content", None)

                text_chunks: list[str] = []
                if raw_content and getattr(raw_content, "parts", None):
                    for part in raw_content.parts:
                        if getattr(part, "thought", False):
                            continue
                        part_text = getattr(part, "text", None)
                        if part_text:
                            text_chunks.append(part_text)
                out_text = "".join(text_chunks)

                usage = getattr(resp, "usage_metadata", None)
                tokens = int(getattr(usage, "total_token_count", 0) or max(1, len(out_text) // 4))
                self.breaker.record_success()
                metrics.record_llm_usage(tokens, latency_ms, model_name)

                proposals: list[ToolCallProposal] = []
                for fc in getattr(resp, "function_calls", None) or []:
                    proposals.append(
                        ToolCallProposal(
                            tool_name=fc.name,  # type: ignore[arg-type]
                            arguments=dict(fc.args or {}),
                            rationale=f"Gemini tool call '{fc.name}'",
                        )
                    )

                return LLMToolTurnResult(
                    tool_calls=proposals,
                    text=out_text.strip(),
                    model_used=model_name,
                    tokens_used=tokens,
                    raw_model_content=raw_content,
                )
            except Exception as exc:  # noqa: BLE001
                self.breaker.record_failure()
                metrics.errors += 1
                logger.warning(f"Gemini tool turn on '{model_name}' failed, falling back: {exc}")

        return None

    async def generate(self, prompt: str, *, complexity: str = "fast", system: str = "") -> tuple[str, str, int]:
        cache_key = hashlib.sha256(f"{complexity}|{system}|{prompt}".encode("utf-8")).hexdigest()
        cached = self.db.get_cached_llm(cache_key)
        if cached:
            text, model = cached
            metrics.record_llm_usage(0, 0.2, model, cached=True)
            return text, f"{model} (cached)", 0

        if not self._client or self.breaker.is_open:
            return self._offline_response(prompt, complexity), "offline-simulator", 0

        models_to_try = (
            [self.settings.gemini_pro_model, self.settings.gemini_fast_model]
            if complexity == "pro"
            else [self.settings.gemini_fast_model]
        )

        for model_name in models_to_try:
            t0 = time.perf_counter()
            try:
                full_prompt = f"{system}\n\n{prompt}".strip() if system else prompt

                async def _call() -> tuple[str, int]:
                    import asyncio

                    def _sync() -> tuple[str, int]:
                        resp = self._client.models.generate_content(model=model_name, contents=full_prompt)
                        out_text = getattr(resp, "text", "") or ""
                        usage = getattr(resp, "usage_metadata", None)
                        tokens = int(getattr(usage, "total_token_count", 0) or max(1, len(out_text) // 4))
                        return out_text, tokens

                    return await asyncio.to_thread(_sync)

                text, tokens = await retry_with_backoff(
                    _call, retries=1, base_delay=0.3, timeout_seconds=self.settings.llm_timeout_seconds
                )
                latency_ms = (time.perf_counter() - t0) * 1000
                self.breaker.record_success()
                metrics.record_llm_usage(tokens, latency_ms, model_name)
                self.db.set_cached_llm(cache_key, text, model_name)
                return text, model_name, tokens
            except Exception as exc:  # noqa: BLE001
                self.breaker.record_failure()
                metrics.errors += 1
                logger.warning(f"Gemini model '{model_name}' failed, falling back: {exc}")

        return self._offline_response(prompt, complexity), "offline-fallback", 0

    @staticmethod
    def _offline_response(prompt: str, complexity: str) -> str:
        snippet = prompt.strip().splitlines()[-1][:140] if prompt.strip() else "task"
        return f"[Offline {complexity} summary] Completed safe evaluation for: {snippet}"
