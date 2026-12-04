"""Unit tests for DocPedia API health and configuration."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_health_endpoint_returns_defaults() -> None:
    app = create_app(Settings())
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "docpedia-api"
    assert payload["environment"] == "local"
    assert payload["aws_region"] == "ap-south-1"
    assert payload["advisory_only"] is True
    assert "advisory only" in payload["disclaimer"].lower()
    assert payload["models"] == {
        "fast_model": "in.anthropic.claude-haiku-4-5-20251001-v1:0",
        "answer_model": "in.anthropic.claude-haiku-4-5-20251001-v1:0",
        "embedding_model": "amazon.titan-embed-text-v2:0",
    }


def test_health_endpoint_reads_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "chat-dev")
    monkeypatch.setenv("BEDROCK_FAST_MODEL_ID", "in.anthropic.claude-haiku-4-5-20251001-v1:0")
    monkeypatch.setenv("BEDROCK_ANSWER_MODEL_ID", "in.anthropic.claude-sonnet-5")
    monkeypatch.setenv("BEDROCK_EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")

    app = create_app(Settings())
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["environment"] == "chat-dev"
    assert payload["models"]["answer_model"] == "in.anthropic.claude-sonnet-5"


def test_cors_allows_localhost_3000() -> None:
    app = create_app(Settings())
    client = TestClient(app)

    response = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_openapi_schema_exposes_health_endpoint() -> None:
    app = create_app(Settings())
    client = TestClient(app)

    response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert "/health" in schema["paths"]
    assert "HealthResponse" in schema["components"]["schemas"]
