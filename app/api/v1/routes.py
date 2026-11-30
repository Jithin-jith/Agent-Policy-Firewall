from fastapi import APIRouter, Depends, HTTPException, status
from app.agents.orchestrator import AgentOrchestrator, SCENARIOS
from app.core.config import Settings, get_settings
from app.core.observability import metrics
from app.core.security import Principal, SlidingWindowRateLimiter, get_principal, require_permissions
from app.db.database import FirewallDatabase
from app.schemas.models import (
    AgentRunResponse,
    HitlDecisionRequest,
    LintRulesRequest,
    LintRulesResponse,
    RunRequest,
    ScenarioInfo,
)
from app.services.llm_router import GeminiRouter
from app.services.local_classifier import LocalInjectionClassifier
from app.services.policy_engine import PolicyEngine
from app.services.tool_broker import SandboxedToolBroker

router = APIRouter(prefix="/api/v1", tags=["v1"])
_rate_limiter = SlidingWindowRateLimiter()
_singletons: dict = {}


def get_runtime(settings: Settings = Depends(get_settings)) -> dict:
    """Lazy-initialized dependency container for swappable services."""
    if "db" not in _singletons:
        db = FirewallDatabase(settings.database_path)
        classifier = LocalInjectionClassifier(mode=settings.local_ml_mode)
        policy = PolicyEngine(settings.load_policy_yaml(), classifier)
        broker = SandboxedToolBroker(settings.sandbox_dir, db)
        llm = GeminiRouter(settings, db)
        orchestrator = AgentOrchestrator(settings, db, policy, broker, llm)
        _singletons.update(
            {"db": db, "classifier": classifier, "policy": policy, "broker": broker, "llm": llm, "orchestrator": orchestrator}
        )
    return _singletons


@router.get("/scenarios", response_model=list[ScenarioInfo])
async def list_scenarios(principal: Principal = Depends(get_principal)) -> list[ScenarioInfo]:
    require_permissions(principal, ["read"])
    return list(SCENARIOS.values())


@router.get("/rules")
async def get_default_rules(principal: Principal = Depends(get_principal)) -> dict:
    require_permissions(principal, ["read"])
    return {"source": "samples/AGENTS.md", "rules_text": AgentOrchestrator._load_default_rules()}


@router.post("/lint-rules", response_model=LintRulesResponse)
async def lint_rules(
    payload: LintRulesRequest,
    principal: Principal = Depends(get_principal),
    rt: dict = Depends(get_runtime),
) -> LintRulesResponse:
    require_permissions(principal, ["lint"])
    return rt["policy"].lint_markdown_rules(payload.rules_text)


@router.post("/runs", response_model=AgentRunResponse)
async def create_run(
    payload: RunRequest,
    principal: Principal = Depends(get_principal),
    rt: dict = Depends(get_runtime),
) -> AgentRunResponse:
    require_permissions(principal, ["run"])
    _rate_limiter.check(principal.tenant_id)
    return await rt["orchestrator"].run(payload, tenant_id=principal.tenant_id)


@router.post("/runs/{run_id}/approve", response_model=AgentRunResponse)
async def approve_run_action(
    run_id: str,
    payload: HitlDecisionRequest,
    principal: Principal = Depends(get_principal),
    rt: dict = Depends(get_runtime),
) -> AgentRunResponse:
    require_permissions(principal, ["approve"])
    try:
        return await rt["orchestrator"].resolve_hitl(
            run_id, payload.approved, payload.reviewer_note, tenant_id=principal.tenant_id
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/runs/{run_id}/rollback", response_model=AgentRunResponse)
async def rollback_run(
    run_id: str,
    principal: Principal = Depends(get_principal),
    rt: dict = Depends(get_runtime),
) -> AgentRunResponse:
    require_permissions(principal, ["rollback"])
    try:
        return await rt["orchestrator"].rollback(run_id, tenant_id=principal.tenant_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/metrics")
async def get_metrics(principal: Principal = Depends(get_principal), rt: dict = Depends(get_runtime)) -> dict:
    require_permissions(principal, ["read"])
    snap = metrics.snapshot()
    snap["local_ml"] = rt["classifier"].status()
    return snap


@router.get("/audit-logs")
async def get_audit_logs(principal: Principal = Depends(get_principal), rt: dict = Depends(get_runtime)) -> list[dict]:
    require_permissions(principal, ["read"])
    return rt["db"].list_audit_logs(principal.tenant_id)


@router.get("/dlq")
async def get_dlq(principal: Principal = Depends(get_principal), rt: dict = Depends(get_runtime)) -> list[dict]:
    require_permissions(principal, ["read"])
    return rt["db"].list_dlq()


@router.get("/workspace/state")
async def get_workspace_state(principal: Principal = Depends(get_principal), rt: dict = Depends(get_runtime)) -> dict:
    require_permissions(principal, ["read"])
    return rt["broker"].inspect_state()


@router.post("/workspace/reset")
async def reset_workspace(principal: Principal = Depends(get_principal), rt: dict = Depends(get_runtime)) -> dict:
    require_permissions(principal, ["reset"])
    rt["broker"].reset_sandbox()
    return {"status": "reset", "workspace": rt["broker"].inspect_state()}
