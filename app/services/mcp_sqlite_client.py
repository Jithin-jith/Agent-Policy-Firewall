import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


DEFAULT_SQLITE_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "read_query",
        "description": "Execute a SELECT query on the SQLite database",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "SELECT SQL query to execute"}},
            "required": ["query"],
        },
    },
    {
        "name": "write_query",
        "description": "Execute an INSERT, UPDATE, DELETE, DROP, or ALTER query on the SQLite database",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "SQL query to execute"}},
            "required": ["query"],
        },
    },
    {
        "name": "create_table",
        "description": "Create a new table in the SQLite database",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "CREATE TABLE SQL statement"}},
            "required": ["query"],
        },
    },
    {
        "name": "list_tables",
        "description": "List all tables in the SQLite database",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "describe_table",
        "description": "Get the schema information for a specific table",
        "input_schema": {
            "type": "object",
            "properties": {"table_name": {"type": "string", "description": "Name of the table to describe"}},
            "required": ["table_name"],
        },
    },
]


class SqliteMcpClient:
    """Client wrapper around the official Python mcp-server-sqlite stdio server."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(Path(db_path).resolve())

    def _server_params(self) -> StdioServerParameters:
        return StdioServerParameters(
            command=sys.executable,
            args=["-c", "from mcp_server_sqlite import main; main()", "--db-path", self.db_path],
        )

    @asynccontextmanager
    async def session(self) -> AsyncIterator[ClientSession]:
        """Spawn mcp-server-sqlite over stdio and yield an initialized ClientSession."""
        async with stdio_client(self._server_params()) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as mcp_session:
                await mcp_session.initialize()
                yield mcp_session

    @staticmethod
    async def list_tools(session: ClientSession) -> list[dict[str, Any]]:
        """Discover tool schemas exposed by mcp-server-sqlite (excluding memo insights)."""
        result = await session.list_tools()
        tools: list[dict[str, Any]] = []
        for tool in result.tools:
            if tool.name == "append_insight":
                continue
            tools.append(
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "input_schema": tool.inputSchema or {"type": "object", "properties": {}},
                }
            )
        return tools

    @staticmethod
    async def call_tool(session: ClientSession, name: str, arguments: dict[str, Any]) -> str:
        """Invoke a tool on the active MCP session and return flattened text output."""
        res = await session.call_tool(name, arguments=arguments)
        chunks: list[str] = []
        for item in res.content:
            text = getattr(item, "text", None)
            chunks.append(text if text is not None else str(item))
        output = "\n".join(chunks).strip()
        if getattr(res, "isError", False):
            raise RuntimeError(output or f"MCP tool '{name}' returned an error")
        return output
