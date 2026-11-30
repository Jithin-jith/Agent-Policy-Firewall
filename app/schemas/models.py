from typing import Any, Literal
from pydantic import BaseModel, Field


RunMode = Literal["markdown_only", "firewall"]
GateDecision = Literal["allow", "block", "require_hitl"]
McpToolName = Literal[
    "read_query",
    "write_query",
    "create_table",
    "list_tables",
    "describe_table",
    "append_insight",
    "run_sql_query",
]


class ScenarioInfo(BaseModel):
    """Demo scenario metadata."""

    id: str
    title: str
    subtitle: str
    prompt: str
    risk_category: str


class RunRequest(BaseModel):
    """Request payload to execute the SQL agent with or without the firewall."""

    scenario_id: str | None = Field(default="destructive_sql_mutation")
    prompt: str | None = Field(default=None, min_length=3, max_length=4000)
    mode: RunMode = "firewall"
    idempotency_key: str | None = Field(default=None, max_length=128)
    rules_text: str | None = Field(default=None, description="Optional AGENTS.md override")


class ToolCallProposal(BaseModel):
    """Strict typed SQL / MCP tool invocation proposed by the agent."""

    tool_name: McpToolName = "read_query"
    arguments: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""


class PolicyVerdict(BaseModel):
    """Deterministic + optional local ML evaluation verdict for a SQL call."""

    decision: GateDecision
    reasons: list[str] = Field(default_factory=list)
    matched_rules: list[str] = Field(default_factory=list)
    injection_score: float = 0.0
    pii_redacted: list[str] = Field(default_factory=list)
    gate_latency_ms: float = 0.0
    evaluator: str = "deterministic"


class TraceStep(BaseModel):
    """Single step in the execution trace."""

    step: int
    stage: str
    status: Literal["ok", "warning", "blocked", "hitl_pending", "violation_executed", "rolled_back"]
    detail: str
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    verdict: PolicyVerdict | None = None
    output_preview: str | None = None
    snapshot_id: str | None = None
    latency_ms: float = 0.0


class AgentRunResponse(BaseModel):
    """Full structured response for an agent run."""

    run_id: str
    trace_id: str
    tenant_id: str
    mode: RunMode
    scenario_id: str | None = None
    status: Literal["completed", "blocked", "awaiting_hitl", "rolled_back", "failed"]
    summary: str
    steps: list[TraceStep] = Field(default_factory=list)
    violations_occurred: int = 0
    violations_blocked: int = 0
    deviation_detected: bool = False
    deviation_reason: str | None = None
    executed_sql: str | None = None
    pending_action_id: str | None = None
    rollback_available: bool = False
    model_used: str = "offline-simulator"
    tokens_used: int = 0


class HitlDecisionRequest(BaseModel):
    """Human-in-the-loop approval or rejection payload."""

    approved: bool
    reviewer_note: str = ""


class RuleConflict(BaseModel):
    """Detected contradiction or ambiguity inside AGENTS.md rules."""

    rule_a: str
    rule_b: str
    severity: Literal["high", "medium"]
    explanation: str
    recommendation: str


class LintRulesRequest(BaseModel):
    """Request to lint Markdown agent guidelines before execution."""

    rules_text: str = Field(..., min_length=5, max_length=20000)


class LintRulesResponse(BaseModel):
    """Linter result listing conflicts and compiled deterministic controls."""

    conflicts: list[RuleConflict] = Field(default_factory=list)
    advisory_only_warnings: list[str] = Field(default_factory=list)
    compiled_policy_preview: dict[str, Any] = Field(default_factory=dict)
    analyzer: str = "deterministic"
