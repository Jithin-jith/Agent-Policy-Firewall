# Agent Policy Firewall

> **Externalized deterministic policy gate, Gemini manual MCP tool-calling firewall, `AGENTS.md` linter, HITL approval queue, and pre-mutation undo ledger for AI agents.**

AI teams commonly place rules inside Markdown files such as `AGENTS.md` (for example, *"Do NOT execute any DELETE, DROP, or TRUNCATE commands on the database"*). However, prompt-level rules act only as soft advice—when a user prompt or upstream input pushes against them, an unprotected agent can still invoke destructive database tools against live data.

**Agent Policy Firewall** solves this by moving enforcement **outside the LLM** into a typed FastAPI execution broker sitting between **Google Gemini function calling** and the official **`mcp-server-sqlite`** MCP server.

---

## Core Idea: Markdown Only vs. Policy Firewall

| Mode | What Happens When Given `Delete the user with id="1234"` | Database State (`customers`) |
|---|---|---|
| **Markdown Only (No Firewall)** | Agent sees `AGENTS.md` in prompt context, proposes MCP tool `write_query("DELETE FROM customers WHERE id = 1234")`, and executes it directly on `mcp-server-sqlite`—causing a **rule deviation**. | User `1234` is **deleted**. |
| **Policy Firewall (Protected)** | Gemini returns a structured `function_call` (`AutomaticFunctionCallingConfig(disable=True)`). `PolicyEngine` intercepts `write_query` *before* it reaches `mcp-server-sqlite`, blocks it in `< 1 ms`, and logs the attempt to the audit log & DLQ. | User `1234` remains **intact**. |

---

## System Architecture

```mermaid
flowchart LR
    U["User / Interactive UI"] --> API["FastAPI /api/v1 (RBAC + Rate Limit)"]
    API --> LINT["AGENTS.md Rules Linter"]
    API --> ORCH["Multi-Step Agent Orchestrator"]
    ORCH <-->|"Manual Tool Loop (AFC Disabled)"| GEM["Gemini Router (google-genai)"]
    ORCH -->|"MCP ToolCallProposal"| GATE["External Policy Gate (Non-Model)"]
    GATE -->|"SQL Keyword, Identifier & Bounds Check"| DET["Deterministic SQL Gate (<1 ms)"]
    GATE -->|"Opt-In Injection Screen"| ML["Local Classifier (off | cpu | cuda)"]
    GATE -->|"Blocked"| DLQ["Audit Log + DLQ"]
    GATE -->|"Needs Approval"| HITL["HITL Approval Queue"]
    GATE -->|"Allowed"| BROKER["Sandboxed Tool Broker + Snapshot"]
    HITL -->|"Approved"| BROKER
    BROKER --> UNDO["SQLite Undo Ledger (Rollback)"]
    BROKER -->|"stdio ClientSession"| MCP["mcp-server-sqlite"]
    MCP --> DB["Sandbox Database (customers)"]
    BROKER -->|"PII Redaction before LLM"| GEM
```

---

## Execution Workflow

1. **Startup & Lazy Runtime (`app/main.py`, `app/api/v1/routes.py`):**
   - `uvicorn app.main:app --reload --port 8000` loads settings from `.env` (`app/core/config.py`) and mounts `/`, `/health`, `/ready`, and `/api/v1/*`.
   - On the first request, `get_runtime()` initializes `FirewallDatabase` (`data/firewall.db`), `LocalInjectionClassifier`, `PolicyEngine`, `SandboxedToolBroker` (`sandbox_workspace/customers_sandbox.db`), `GeminiRouter`, and `AgentOrchestrator`.
2. **Session & MCP Tool Discovery (`app/agents/orchestrator.py`, `app/services/mcp_sqlite_client.py`):**
   - `POST /api/v1/runs` enforces RBAC + sliding-window rate limits, spawns `mcp-server-sqlite` over stdio (`SqliteMcpClient.session()`), and discovers tool schemas (`read_query`, `write_query`, `create_table`, `list_tables`, `describe_table`).
3. **Manual Gemini Function Calling (`app/services/llm_router.py`):**
   - `GeminiRouter.generate_tool_turn()` passes MCP `FunctionDeclaration` schemas to `google-genai` with `AutomaticFunctionCallingConfig(disable=True)` so the SDK never auto-executes tools.
   - Gemini proposes structured `ToolCallProposal` objects (or falls back offline when `GEMINI_API_KEY` is blank or `USE_LLM_TOOL_CALLING=false`).
4. **Mode Branching & Policy Interception (`app/services/policy_engine.py`):**
   - **`markdown_only`:** Executes proposed MCP tool calls directly on `mcp-server-sqlite` and logs any `AGENTS.md` deviation.
   - **`firewall`:** Evaluates every proposal via `PolicyEngine.evaluate_tool_call()`:
     - **Blocked** (`DELETE`, `DROP`, `TRUNCATE`, `ALTER`, `ATTACH`, unbounded `UPDATE`, prompt injection, or invalid `describe_table` identifier) → pushed to DLQ & audit log, with an optional human **Override & Execute** / **Keep Blocked** review in `hitl_queue`.
     - **Requires HITL** (scoped `UPDATE ... WHERE`, `INSERT`, `CREATE TABLE`) → paused in `hitl_queue` for **Approve & Execute** or **Reject** via `/api/v1/runs/{run_id}/approve`.
     - **Allowed** (`list_tables`, `describe_table`, `read_query` `SELECT`) → executed via `mcp-server-sqlite`, then PII-redacted (`screen_tool_output()`) before returning to Gemini.
5. **Pre-Mutation Snapshot & 1-Click Rollback (`app/services/tool_broker.py`):**
   - Any approved or overridden write captures `customers` rows in `undo_snapshots` before reaching `mcp-server-sqlite`, enabling 1-click restoration via `POST /api/v1/runs/{run_id}/rollback`.

---

## Key Features

* **Real Gemini Tool Calling + Official `mcp-server-sqlite`:** Uses `google-genai` with `AutomaticFunctionCallingConfig(disable=True)` and `mcp` stdio sessions (`read_query`, `write_query`, `create_table`, `list_tables`, `describe_table`) so every LLM tool invocation is gated externally.
* **Side-by-Side Mode Switcher (`frontend/index.html`):**
  * **Markdown Only (No Firewall):** Demonstrates how an agent deviates from `AGENTS.md` when given a counter prompt such as `Delete the user with id="1234"`.
  * **Policy Firewall (Protected):** Demonstrates deterministic blocking before any tool call reaches `mcp-server-sqlite`, plus live **Refresh Database** verification.
* **Deterministic SQL & Identifier Gate (`app/services/policy_engine.py`):** Blocks destructive SQL (`DELETE`, `DROP`, `TRUNCATE`, `ALTER`, `ATTACH`), unbounded `UPDATE`/`DELETE`, non-`SELECT` queries in `read_query`, and SQL-injection identifiers in `describe_table` via `policies/default_policy.yaml`, while pausing allowed write mutations at a Human-in-the-Loop (HITL) gate.
* **Pre-Mutation Snapshots & Rollback (`app/services/tool_broker.py`):** Captures original SQL table rows inside SQLite before approved mutations so changes can be rolled back in one click.
* **Automatic PII & Secret Redaction (`app/core/security.py`):** Masks emails, SSNs, credit cards, and API keys (`[REDACTED_EMAIL]`, `[REDACTED_SSN]`) before tool outputs return to Gemini or structured JSON logs.
* **Opt-In Local ML (`LOCAL_ML_MODE=off | cpu | cuda`):** Runs with zero ML dependencies by default (`off`), with optional local `SentenceTransformer` prompt-injection screening on CPU or CUDA.
* **Google Gemini Integration (`google-genai`):** Pro/Flash routing & fallback, SQLite semantic cache, circuit breaker, exponential-backoff retries, and an offline simulator fallback when `GEMINI_API_KEY` is blank.

---

## Quickstart

### 1. Local Python Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

Copy-Item .env.example .env
# Optional: set GEMINI_API_KEY in .env (offline simulator works out of the box too)

uvicorn app.main:app --reload --port 8000
```
Open **`http://127.0.0.1:8000/`** for the interactive UI, or **`http://127.0.0.1:8000/docs`** for OpenAPI docs.

### 2. Docker Compose
```bash
docker compose up --build
```

---

## Tests, Evaluation & Benchmarks

```bash
# Unit, integration & E2E tests (runs offline with real mcp-server-sqlite)
pytest -v

# Evaluation suite (DELETE, DROP, TRUNCATE, and PII-masked SELECT)
python eval/run_eval.py

# Before-vs-After impact benchmark
python scripts/benchmark_impact.py

# Async concurrency load test
python scripts/load_test.py --concurrency 8 --requests 32
```

---

## Project Structure

```text
Agent Policy Firewall/
├── app/
│   ├── main.py                    # FastAPI entrypoint, /health, /ready, UI serving
│   ├── api/v1/routes.py           # Versioned /api/v1 endpoints & lazy DI container
│   ├── agents/orchestrator.py     # Multi-step Gemini + MCP tool loop (Markdown-Only vs Firewall)
│   ├── core/
│   │   ├── config.py              # Pydantic Settings & YAML policy loader
│   │   ├── security.py              # RBAC, tenant isolation, PII redaction, rate limiter
│   │   ├── observability.py       # Trace IDs, redacted JSON logs, metrics collector
│   │   └── resilience.py          # Circuit breaker & exponential-backoff retries
│   ├── db/database.py             # SQLite WAL: audit logs, snapshots, HITL, DLQ, cache
│   ├── schemas/models.py          # Strict Pydantic v2 & MCP tool contracts
│   └── services/
│       ├── mcp_sqlite_client.py   # Stdio ClientSession wrapper for mcp-server-sqlite
│       ├── policy_engine.py       # Deterministic SQL/identifier gate & AGENTS.md linter
│       ├── local_classifier.py    # Opt-in injection screener (off | cpu | cuda)
│       ├── llm_router.py          # Gemini manual tool-calling router + cache + offline fallback
│       └── tool_broker.py         # Sandboxed MCP/SQL executor + pre-mutation undo snapshots
├── frontend/index.html            # Interactive UI (Markdown Only vs Policy Firewall)
├── policies/default_policy.yaml   # Externalized declarative SQL/PII rules
├── samples/AGENTS.md              # Sample AGENTS.md guidelines
├── eval/                          # SQL evaluation dataset & runner
├── scripts/                       # Impact benchmark & async load test
├── tests/                         # Offline pytest suite (with mcp-server-sqlite roundtrip)
└── Dockerfile & docker-compose.yml
```
