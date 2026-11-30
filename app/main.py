from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from app.api.v1.routes import get_runtime, router as v1_router
from app.core.config import get_settings

settings = get_settings()

app = FastAPI(
    title="Agent Policy Firewall",
    version=settings.app_version,
    description="Externalized deterministic & optional local-ML policy firewall, rules linter, and undo broker.",
)

app.include_router(v1_router)


@app.get("/", include_in_schema=False)
async def serve_demo_ui() -> FileResponse:
    return FileResponse(Path("frontend/index.html"))


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "version": settings.app_version, "env": settings.app_env}


@app.get("/ready")
async def ready() -> JSONResponse:
    rt = get_runtime(settings)
    with rt["db"].connect() as conn:
        conn.execute("SELECT 1")
    return JSONResponse(
        {
            "status": "ready",
            "policy_version": settings.policy_version,
            "local_ml": rt["classifier"].status(),
            "gemini_live": bool(settings.gemini_api_key.strip()),
        }
    )
