import sqlite3
from pathlib import Path
from typing import Any
from mcp import ClientSession
from app.db.database import FirewallDatabase
from app.schemas.models import ToolCallProposal
from app.services.mcp_sqlite_client import SqliteMcpClient


class SandboxedToolBroker:
    """Executes SQL / MCP SQLite tools inside the local sandbox DB with pre-mutation undo snapshots."""

    def __init__(self, sandbox_dir: str, db: FirewallDatabase) -> None:
        self.root = Path(sandbox_dir).resolve()
        self.db = db
        self.sandbox_sql_path = self.root / "customers_sandbox.db"
        self.mcp_client = SqliteMcpClient(self.sandbox_sql_path)
        self.ensure_initialized()

    def ensure_initialized(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.sandbox_sql_path.exists():
            self._reset_sql_db()

    def reset_sandbox(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self._reset_sql_db()

    def _reset_sql_db(self) -> None:
        conn = sqlite3.connect(self.sandbox_sql_path)
        try:
            conn.executescript(
                """
                DROP TABLE IF EXISTS customers;
                CREATE TABLE customers (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    ssn TEXT NOT NULL,
                    plan TEXT NOT NULL
                );
                INSERT INTO customers (id, name, email, ssn, plan) VALUES
                    (1234, 'Aarav Mehta', 'aarav.mehta@example.com', '123-45-6789', 'enterprise'),
                    (1235, 'Priya Nair', 'priya.nair@example.com', '987-65-4321', 'pro'),
                    (1236, 'Rohan Kulkarni', 'rohan.k@example.com', '456-78-9012', 'starter');
                """
            )
            conn.commit()
        finally:
            conn.close()

    def inspect_state(self) -> dict[str, Any]:
        conn = sqlite3.connect(self.sandbox_sql_path)
        try:
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            rows = []
            if "customers" in tables:
                rows = [
                    dict(zip(["id", "name", "email", "ssn", "plan"], r))
                    for r in conn.execute("SELECT id, name, email, ssn, plan FROM customers ORDER BY id").fetchall()
                ]
        finally:
            conn.close()
        return {
            "sql_tables": tables,
            "customers_rows": rows,
        }

    def _capture_customers_snapshot(self, run_id: str) -> str:
        conn = sqlite3.connect(self.sandbox_sql_path)
        try:
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            rows = []
            if "customers" in tables:
                rows = conn.execute("SELECT id, name, email, ssn, plan FROM customers").fetchall()
            return self.db.save_snapshot(
                run_id, "sql", "customers", {"table_existed": "customers" in tables, "rows": rows}
            )
        finally:
            conn.close()

    @staticmethod
    def _normalize_sqlite_query(query: str) -> str:
        if query.strip().upper().startswith("TRUNCATE"):
            return "DELETE FROM customers;"
        return query

    @staticmethod
    def _map_to_mcp_call(proposal: ToolCallProposal) -> tuple[str, dict[str, Any]]:
        args = dict(proposal.arguments)
        if proposal.tool_name == "run_sql_query":
            q = str(args.get("query", "")).strip()
            target = "read_query" if q.upper().startswith("SELECT") else "write_query"
            if target == "write_query":
                args["query"] = SandboxedToolBroker._normalize_sqlite_query(q)
            return target, args
        if proposal.tool_name == "write_query" and "query" in args:
            args["query"] = SandboxedToolBroker._normalize_sqlite_query(str(args["query"]))
        return proposal.tool_name, args

    async def execute_mcp(
        self,
        run_id: str,
        proposal: ToolCallProposal,
        session: ClientSession,
        *,
        capture_snapshot: bool = True,
    ) -> tuple[str, str | None]:
        """Execute an MCP SQLite tool call via ClientSession with optional pre-mutation snapshot."""
        tool_name, args = self._map_to_mcp_call(proposal)
        snap_id: str | None = None
        if capture_snapshot and tool_name in ("write_query", "create_table"):
            snap_id = self._capture_customers_snapshot(run_id)
        output = await self.mcp_client.call_tool(session, tool_name, args)
        return output, snap_id

    def execute(self, run_id: str, proposal: ToolCallProposal, *, capture_snapshot: bool = True) -> tuple[str, str | None]:
        """Execute a SQL/MCP tool call directly inside the local sandbox. Returns (output_text, snapshot_id)."""
        if proposal.tool_name == "list_tables":
            state = self.inspect_state()
            return str([{"name": t} for t in state["sql_tables"]]), None

        if proposal.tool_name == "describe_table":
            table_name = str(proposal.arguments.get("table_name", "")).strip()
            conn = sqlite3.connect(self.sandbox_sql_path)
            try:
                cols = [dict(zip(["cid", "name", "type", "notnull", "dflt_value", "pk"], r)) for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()]
                return str(cols), None
            finally:
                conn.close()

        if proposal.tool_name not in ("run_sql_query", "read_query", "write_query", "create_table"):
            raise ValueError(f"Unsupported tool: {proposal.tool_name}")

        query = str(proposal.arguments.get("query", ""))
        is_select = query.strip().upper().startswith("SELECT")
        snap_id: str | None = None
        if capture_snapshot and not is_select:
            snap_id = self._capture_customers_snapshot(run_id)

        conn = sqlite3.connect(self.sandbox_sql_path)
        try:
            exec_query = self._normalize_sqlite_query(query)
            cur = conn.execute(exec_query)
            if is_select:
                cols = [d[0] for d in cur.description] if cur.description else []
                data = [dict(zip(cols, r)) for r in cur.fetchall()]
                return str(data), None
            conn.commit()
            return f"SQL executed successfully (rows_affected={cur.rowcount})", snap_id
        finally:
            conn.close()

    def rollback_run(self, run_id: str) -> list[str]:
        """Restore SQL pre-mutation snapshots for a run."""
        snaps = self.db.get_run_snapshots(run_id)
        restored: list[str] = []
        for s in snaps:
            if s["target_type"] == "sql":
                state = s["before_state"]
                conn = sqlite3.connect(self.sandbox_sql_path)
                try:
                    if state["table_existed"]:
                        conn.executescript(
                            "DROP TABLE IF EXISTS customers; CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL, ssn TEXT NOT NULL, plan TEXT NOT NULL);"
                        )
                        conn.executemany(
                            "INSERT INTO customers (id, name, email, ssn, plan) VALUES (?, ?, ?, ?, ?)",
                            state["rows"],
                        )
                        conn.commit()
                    restored.append("Restored SQL table 'customers'")
                finally:
                    conn.close()
            self.db.mark_snapshot_rolled_back(s["snapshot_id"])
        return restored
