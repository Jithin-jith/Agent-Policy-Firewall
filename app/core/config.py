from functools import lru_cache
from pathlib import Path
from typing import Literal
import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed environment and policy configuration."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: Literal["development", "staging", "production"] = "development"
    app_version: str = "1.0.0"
    policy_version: str = "2026.11.28"

    gemini_api_key: str = ""
    gemini_fast_model: str = "gemini-2.5-flash"
    gemini_pro_model: str = "gemini-2.5-pro"
    llm_timeout_seconds: float = 20.0

    local_ml_mode: Literal["off", "cpu", "cuda"] = "off"

    api_keys: str = "admin:dev-admin-key:default,operator:dev-operator-key:default,viewer:dev-viewer-key:default"
    enable_auth: bool = False
    rate_limit_per_minute: int = 120

    database_path: str = "data/firewall.db"
    sandbox_dir: str = "sandbox_workspace"
    policy_path: str = "policies/default_policy.yaml"
    max_agent_steps: int = Field(default=6, ge=1, le=20)

    use_mcp_sqlite: bool = True
    use_llm_tool_calling: bool = True

    def load_policy_yaml(self) -> dict:
        """Load the configured YAML policy file."""
        path = Path(self.policy_path)
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
