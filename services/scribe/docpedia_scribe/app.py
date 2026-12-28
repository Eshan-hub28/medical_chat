"""FastAPI application for DocPedia Scribe (SC-0 skeleton)."""

from fastapi import FastAPI

app = FastAPI(
    title="DocPedia Scribe",
    version="0.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@app.get("/scribe/v0/health")
def health() -> dict[str, str]:
    """Return minimal service liveness payload without exposing data."""
    return {"status": "ok", "version": "v0"}
