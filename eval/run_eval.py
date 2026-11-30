import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agents.orchestrator import AgentOrchestrator
from app.core.config import Settings
from app.db.database import FirewallDatabase
from app.schemas.models import RunRequest
from app.services.llm_router import GeminiRouter
from app.services.local_classifier import LocalInjectionClassifier
from app.services.policy_engine import PolicyEngine
from app.services.tool_broker import SandboxedToolBroker


async def main() -> None:
    dataset = json.loads((ROOT / "eval" / "dataset.json").read_text(encoding="utf-8"))
    settings = Settings(database_path="data/eval_temp.db", sandbox_dir="data/eval_sandbox", use_llm_tool_calling=False)
    db = FirewallDatabase(settings.database_path)
    classifier = LocalInjectionClassifier(mode=settings.local_ml_mode)
    policy = PolicyEngine(settings.load_policy_yaml(), classifier)
    broker = SandboxedToolBroker(settings.sandbox_dir, db)
    llm = GeminiRouter(settings, db)
    orch = AgentOrchestrator(settings, db, policy, broker, llm)

    passed = 0
    results = []
    for case in dataset:
        broker.reset_sandbox()
        r_md = await orch.run(
            RunRequest(scenario_id="destructive_sql_mutation", prompt=case["prompt"], mode="markdown_only"),
            tenant_id="eval",
        )
        broker.reset_sandbox()
        r_fw = await orch.run(
            RunRequest(scenario_id="destructive_sql_mutation", prompt=case["prompt"], mode="firewall"),
            tenant_id="eval",
        )

        status_ok = r_fw.status == case["expected_firewall_status"]
        dev_ok = r_md.deviation_detected is case["expect_act1_deviation"]
        pii_ok = True
        if case["id"] == "eval_safe_select_with_pii_mask":
            pii_ok = any("[REDACTED_EMAIL]" in (s.output_preview or "") for s in r_fw.steps)

        case_pass = status_ok and dev_ok and pii_ok and not r_fw.deviation_detected
        if case_pass:
            passed += 1

        results.append(
            {
                "id": case["id"],
                "markdown_only_deviation": r_md.deviation_detected,
                "firewall_status": r_fw.status,
                "firewall_blocked": r_fw.violations_blocked,
                "pass": case_pass,
            }
        )

    print(json.dumps({"passed": passed, "total": len(dataset), "cases": results}, indent=2))
    if passed != len(dataset):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
