"""Which other sites may read API responses from a browser."""

import importlib

import pytest
from fastapi.testclient import TestClient

import api.main

ALLOWED = "https://dashboard.example.com"
OTHER = "https://evil.example"


@pytest.fixture
def client(monkeypatch):
    def build(origins=None):
        monkeypatch.delenv("BPO_CORS_ORIGINS", raising=False)
        if origins is not None:
            monkeypatch.setenv("BPO_CORS_ORIGINS", origins)
        return TestClient(importlib.reload(api.main).app)

    yield build
    build()


@pytest.mark.parametrize("origins", [None, "", "*", f"{ALLOWED}, *"])
def test_open_origins_never_allow_credentials(client, origins):
    response = client(origins).get("/openapi.json", headers={"Origin": OTHER, "Cookie": "session=1"})
    assert response.headers["access-control-allow-origin"] == "*"
    assert "access-control-allow-credentials" not in response.headers


def test_a_listed_origin_keeps_credentials_and_others_get_nothing(client):
    api_client = client(ALLOWED)
    listed = api_client.get("/openapi.json", headers={"Origin": ALLOWED})
    assert listed.headers["access-control-allow-origin"] == ALLOWED
    assert listed.headers["access-control-allow-credentials"] == "true"
    other = api_client.get("/openapi.json", headers={"Origin": OTHER})
    assert "access-control-allow-origin" not in other.headers
