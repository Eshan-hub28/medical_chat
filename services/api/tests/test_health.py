"""Unit tests for DocPedia API health and configuration."""

import asyncio
from typing import Any, cast

from fastapi.testclient import TestClient

from app.config import Settings
from app.lambda_handler import handler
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


def test_lambda_handler_serves_health_over_http_api_v2() -> None:
    event = {
        "version": "2.0",
        "routeKey": "GET /health",
        "rawPath": "/health",
        "rawQueryString": "",
        "headers": {"accept": "application/json"},
        "requestContext": {
            "accountId": "718205845785",
            "apiId": "test-api",
            "domainName": "test.execute-api.ap-south-1.amazonaws.com",
            "domainPrefix": "test",
            "http": {
                "method": "GET",
                "path": "/health",
                "protocol": "HTTP/1.1",
                "sourceIp": "127.0.0.1",
                "userAgent": "pytest",
            },
            "requestId": "req-1",
            "routeKey": "GET /health",
            "stage": "$default",
            "time": "04/Dec/2026:17:00:00 +0000",
            "timeEpoch": 1796403600000,
        },
        "isBase64Encoded": False,
    }

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        result = handler(event, cast(Any, None))
    finally:
        loop.close()
        asyncio.set_event_loop(None)

    assert result["statusCode"] == 200
    assert '"status":"ok"' in result["body"] or '"status": "ok"' in result["body"]
    assert "ap-south-1" in result["body"]
