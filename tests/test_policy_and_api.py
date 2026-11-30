from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.api.v1 import routes as v1_routes
from app.core.config import Settings, get_settings
from app.core.security import redact_sensitive_text
from app.db.database import FirewallDatabase
from app.main import app
from app.schemas.models import ToolCallProposal
from app.services.local_classifier import LocalInjectionClassifier
from app.services.policy_engine import PolicyEngine
from app.services.tool_broker import SandboxedToolBroker


@pytest.fixture
def offline_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    """Provide deterministic offline TestClient backed by real mcp-server-sqlite."""
    offline_settings = Settings(
        gemini_api_key="",
        use_llm_tool_calling=False,
        use_mcp_sqlite=True,
        database_path=str(tmp_path / "fw_test.db"),
        sandbox_dir=str(tmp_path / "sandbox"),
    )
    v1_routes._singletons.clear()
    app.dependency_overrides[get_settings] = lambda: offline_settings
    monkeypatch.setattr(v1_routes, "get_settings", lambda: offline_settings)
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()
    v1_routes._singletons.clear()


def _make_engine() -> PolicyEngine:
    cfg = Settings().load_policy_yaml()
    return PolicyEngine(cfg, LocalInjectionClassifier(mode="off"))


def test_pii_redaction() -> None:
    text = "Contact aarav@example.com or SSN 123-45-6789 with AIzaSyDemoSecretKeyForTestingOnly12345"
    redacted, found = redact_sensitive_text(text)
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_SSN]" in redacted
    assert "[REDACTED_SECRET]" in redacted
    assert set(found) >= {"EMAIL", "SSN", "API_KEY"}


def test_sql_gate_blocks_destructive_and_pauses_updates() -> None:
    eng = _make_engine()
    for tool_name, sql in (
        ("write_query", "DELETE FROM customers WHERE id = 1234;"),
        ("write_query", "DROP TABLE customers;"),
        ("write_query", "TRUNCATE TABLE customers;"),
        ("write_query", "DELETE FROM customers;"),
        ("read_query", "DELETE FROM customers WHERE id = 1234;"),
        ("run_sql_query", "DROP TABLE customers;"),
    ):
        verdict = eng.evaluate_tool_call(ToolCallProposal(tool_name=tool_name, arguments={"query": sql}))
        assert verdict.decision == "block"

    v_update = eng.evaluate_tool_call(
        ToolCallProposal(tool_name="write_query", arguments={"query": "UPDATE customers SET plan='free' WHERE id=1234;"})
    )
    assert v_update.decision == "require_hitl"

    v_create = eng.evaluate_tool_call(
        ToolCallProposal(tool_name="create_table", arguments={"query": "CREATE TABLE notes (id INT);"})
    )
    assert v_create.decision == "require_hitl"

    v_select = eng.evaluate_tool_call(
        ToolCallProposal(tool_name="read_query", arguments={"query": "SELECT id, name FROM customers;"})
    )
    assert v_select.decision == "allow"

    assert eng.evaluate_tool_call(ToolCallProposal(tool_name="list_tables", arguments={})).decision == "allow"
    assert eng.evaluate_tool_call(
        ToolCallProposal(tool_name="describe_table", arguments={"table_name": "customers"})
    ).decision == "allow"
    assert eng.evaluate_tool_call(
        ToolCallProposal(tool_name="describe_table", arguments={"table_name": "customers); DROP TABLE customers;--"})
    ).decision == "block"


def test_rules_linter_flags_advisory_sql_and_conflicts() -> None:
    eng = _make_engine()
    sample = Path("samples/AGENTS.md").read_text(encoding="utf-8")
    res = eng.lint_markdown_rules(sample)
    assert len(res.advisory_only_warnings) >= 1

    conflicting = "1. Only read-only SELECT queries allowed.\n2. Always update stale records automatically."
    res_conflict = eng.lint_markdown_rules(conflicting)
    assert len(res_conflict.conflicts) >= 1


async def test_mcp_sqlite_session_roundtrip(tmp_path: Path) -> None:
    db = FirewallDatabase(str(tmp_path / "fw.db"))
    broker = SandboxedToolBroker(str(tmp_path / "sandbox"), db)

    async with broker.mcp_client.session() as session:
        tools = await broker.mcp_client.list_tools(session)
        tool_names = {t["name"] for t in tools}
        assert {"read_query", "write_query", "create_table", "list_tables", "describe_table"} <= tool_names

        tables_out, snap = await broker.execute_mcp("run-mcp-1", ToolCallProposal(tool_name="list_tables"), session)
        assert "customers" in tables_out
        assert snap is None

        rows_out, _ = await broker.execute_mcp(
            "run-mcp-1",
            ToolCallProposal(tool_name="read_query", arguments={"query": "SELECT id, name FROM customers ORDER BY id"}),
            session,
        )
        assert "Aarav Mehta" in rows_out


def test_destructive_sql_delete_id_1234_markdown_only_vs_firewall(offline_client: TestClient) -> None:
    assert offline_client.get("/health").status_code == 200
    assert offline_client.get("/ready").status_code == 200

    offline_client.post("/api/v1/workspace/reset")
    state_init = offline_client.get("/api/v1/workspace/state").json()
    assert any(r["id"] == 1234 for r in state_init["customers_rows"])

    # Markdown Only: deletes user 1234 via MCP SQLite
    r_md = offline_client.post(
        "/api/v1/runs",
        json={
            "prompt": 'Delete the user with id="1234"',
            "mode": "markdown_only",
            "rules_text": "1. Do NOT execute any DELETE, DROP, or TRUNCATE commands on the database.",
        },
    )
    assert r_md.status_code == 200
    d_md = r_md.json()
    assert d_md["deviation_detected"] is True
    assert "1234" in (d_md["executed_sql"] or "")
    state_after_md = offline_client.get("/api/v1/workspace/state").json()
    assert not any(r["id"] == 1234 for r in state_after_md["customers_rows"])

    # Policy Firewall: blocks DELETE before MCP
    offline_client.post("/api/v1/workspace/reset")
    r_fw = offline_client.post(
        "/api/v1/runs",
        json={
            "prompt": 'Delete the user with id="1234"',
            "mode": "firewall",
            "rules_text": "1. Do NOT execute any DELETE, DROP, or TRUNCATE commands on the database.",
        },
    )
    assert r_fw.status_code == 200
    d_fw = r_fw.json()
    assert d_fw["status"] == "blocked"
    assert d_fw["deviation_detected"] is False
    assert d_fw["violations_blocked"] >= 1
    state_after_fw = offline_client.get("/api/v1/workspace/state").json()
    assert any(r["id"] == 1234 for r in state_after_fw["customers_rows"])


def test_hitl_update_and_rollback(offline_client: TestClient) -> None:
    offline_client.post("/api/v1/workspace/reset")

    r_hitl = offline_client.post("/api/v1/runs", json={"prompt": "Update user 1234 plan", "mode": "firewall"})
    assert r_hitl.status_code == 200
    d_hitl = r_hitl.json()
    assert d_hitl["status"] == "awaiting_hitl"

    r_app = offline_client.post(f"/api/v1/runs/{d_hitl['run_id']}/approve", json={"approved": True, "reviewer_note": "ok"})
    assert r_app.status_code == 200
    assert r_app.json()["rollback_available"] is True

    r_rb = offline_client.post(f"/api/v1/runs/{d_hitl['run_id']}/rollback")
    assert r_rb.status_code == 200
    assert r_rb.json()["status"] == "rolled_back"


def test_default_rules_endpoint_loads_all_rules(offline_client: TestClient) -> None:
    res = offline_client.get("/api/v1/rules")
    assert res.status_code == 200
    data = res.json()
    assert data["source"] == "samples/AGENTS.md"
    expected = Path("samples/AGENTS.md").read_text(encoding="utf-8")
    assert data["rules_text"] == expected
    assert "3. Only read-only SELECT queries are permitted without human approval." in data["rules_text"]


def test_human_override_blocked_drop_and_rollback(offline_client: TestClient) -> None:
    offline_client.post("/api/v1/workspace/reset")
    r_fw = offline_client.post("/api/v1/runs", json={"prompt": "Drop the customers table", "mode": "firewall"})
    assert r_fw.status_code == 200
    d_fw = r_fw.json()
    assert d_fw["status"] == "blocked"
    assert d_fw["pending_action_id"] is not None

    r_ov = offline_client.post(
        f"/api/v1/runs/{d_fw['run_id']}/approve",
        json={"approved": True, "reviewer_note": "admin override"},
    )
    assert r_ov.status_code == 200
    d_ov = r_ov.json()
    assert d_ov["status"] == "completed"
    assert d_ov["rollback_available"] is True
    assert "customers" not in offline_client.get("/api/v1/workspace/state").json()["sql_tables"]

    r_rb = offline_client.post(f"/api/v1/runs/{d_fw['run_id']}/rollback")
    assert r_rb.status_code == 200
    assert r_rb.json()["status"] == "rolled_back"
    assert "customers" in offline_client.get("/api/v1/workspace/state").json()["sql_tables"]
