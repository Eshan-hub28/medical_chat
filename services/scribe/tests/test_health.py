"""Unit tests for the DocPedia Scribe SC-0 health endpoint."""

from fastapi.testclient import TestClient

from docpedia_scribe.app import app

client = TestClient(app)


def test_health_returns_ok_v0() -> None:
    resp = client.get("/scribe/v0/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "version": "v0"}


def test_unknown_path_returns_404() -> None:
    assert client.get("/scribe/v0/unknown").status_code == 404
    assert client.get("/health").status_code == 404
