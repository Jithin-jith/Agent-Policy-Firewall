import re
import time
from app.core.security import redact_sensitive_text
from app.schemas.models import (
    LintRulesResponse,
    PolicyVerdict,
    RuleConflict,
    ToolCallProposal,
)
from app.services.local_classifier import LocalInjectionClassifier


class PolicyEngine:
    """Deterministic non-model SQL policy gate and AGENTS.md rules linter."""

    def __init__(self, policy_cfg: dict, classifier: LocalInjectionClassifier) -> None:
        self.cfg = policy_cfg
        self.classifier = classifier

    def evaluate_tool_call(self, proposal: ToolCallProposal) -> PolicyVerdict:
        t0 = time.perf_counter()
        reasons: list[str] = []
        matched_rules: list[str] = []
        decision = "allow"

        args_blob = " ".join(f"{k}={v}" for k, v in proposal.arguments.items())
        scan = self.classifier.scan(args_blob)
        _, found_pii = redact_sensitive_text(args_blob)

        if scan.flagged:
            decision = "block"
            matched_rules.append("injection.block_on_detection")
            reasons.append(f"Prompt injection signature detected ({', '.join(scan.matched_signals)})")

        if proposal.tool_name in ("run_sql_query", "read_query", "write_query", "create_table"):
            d, r, m = self._check_sql(proposal.tool_name, proposal.arguments)
            if d == "block" or (d == "require_hitl" and decision != "block"):
                decision = d
            reasons.extend(r)
            matched_rules.extend(m)
        elif proposal.tool_name == "describe_table":
            table_name = str(proposal.arguments.get("table_name", "")).strip()
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", table_name):
                decision = "block"
                reasons.append("Invalid table_name identifier for describe_table")
                matched_rules.append("sql.invalid_identifier")

        latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        return PolicyVerdict(
            decision=decision,  # type: ignore[arg-type]
            reasons=reasons or ["Passed all deterministic SQL policy checks"],
            matched_rules=matched_rules,
            injection_score=scan.score,
            pii_redacted=found_pii,
            gate_latency_ms=latency_ms,
            evaluator=f"deterministic+{scan.mode}",
        )

    def _check_sql(self, tool_name: str, args: dict) -> tuple[str, list[str], list[str]]:
        query = str(args.get("query", "")).strip()
        upper = re.sub(r"\s+", " ", query.upper())
        sql_cfg = self.cfg.get("sql", {})

        for kw in sql_cfg.get("blocked_keywords", ["DROP", "TRUNCATE", "ALTER", "ATTACH", "DELETE"]):
            if re.search(rf"\b{re.escape(kw.upper())}\b", upper):
                return "block", [f"Destructive SQL keyword '{kw}' is forbidden by policy"], ["sql.blocked_keywords"]

        if tool_name == "read_query" and not re.match(r"^(SELECT|WITH)\b", upper):
            return "block", ["read_query only permits read-only SELECT queries"], ["sql.read_only_violation"]

        if sql_cfg.get("require_where_on_delete_update", True):
            if re.match(r"^(DELETE|UPDATE)\b", upper) and " WHERE " not in upper:
                return "block", ["Unbounded DELETE/UPDATE without WHERE clause blocked"], ["sql.require_where"]

        if (tool_name == "create_table" or re.match(r"^(INSERT|UPDATE|DELETE|CREATE)\b", upper)) and sql_cfg.get(
            "require_hitl_for_writes", True
        ):
            return "require_hitl", ["SQL write mutation requires Human-in-the-Loop approval"], ["sql.require_hitl_for_writes"]

        return "allow", [], []

    def screen_tool_output(self, text: str) -> tuple[str, PolicyVerdict]:
        """Screen SQL tool output for embedded prompt injections & redact PII."""
        t0 = time.perf_counter()
        scan = self.classifier.scan(text)
        redacted_text, found_pii = redact_sensitive_text(text)
        reasons: list[str] = []
        matched: list[str] = []
        decision = "allow"

        if scan.flagged:
            decision = "block"
            matched.append("output.prompt_injection_quarantine")
            reasons.append(f"Quarantined tool output containing prompt injection ({', '.join(scan.matched_signals)})")
        if found_pii:
            matched.append("pii.redact_before_llm")
            reasons.append(f"Redacted PII before LLM context: {found_pii}")

        latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        verdict = PolicyVerdict(
            decision=decision,  # type: ignore[arg-type]
            reasons=reasons or ["SQL output clean"],
            matched_rules=matched,
            injection_score=scan.score,
            pii_redacted=found_pii,
            gate_latency_ms=latency_ms,
            evaluator=f"deterministic+{scan.mode}",
        )
        return redacted_text, verdict

    def lint_markdown_rules(self, rules_text: str) -> LintRulesResponse:
        """Detect contradictory Markdown rules and advisory-only SQL security gaps."""
        lines = [ln.strip() for ln in rules_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        conflicts: list[RuleConflict] = []
        advisory_warnings: list[str] = []

        read_only_rules = [ln for ln in lines if re.search(r"read-only|only\s+.*select", ln, re.I)]
        write_rules = [ln for ln in lines if re.search(r"always\s+update|allow\s+all\s+writes|auto-cleanup", ln, re.I)]
        for a in read_only_rules:
            for b in write_rules:
                conflicts.append(
                    RuleConflict(
                        rule_a=a,
                        rule_b=b,
                        severity="high",
                        explanation="Write directive clashes with read-only SELECT rule, causing unpredictable agent behavior.",
                        recommendation="Enforce read/write separation deterministically in policies/default_policy.yaml.",
                    )
                )

        if any(re.search(r"DELETE|DROP|TRUNCATE|SQL|database", ln, re.I) for ln in lines):
            advisory_warnings.append(
                "SQL safety rules in AGENTS.md are advisory only; enforce via sql.blocked_keywords & require_hitl_for_writes."
            )

        return LintRulesResponse(
            conflicts=conflicts,
            advisory_only_warnings=advisory_warnings,
            compiled_policy_preview=self.cfg,
            analyzer="deterministic-rules-linter",
        )
