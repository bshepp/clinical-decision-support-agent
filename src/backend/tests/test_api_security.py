"""
Security tests for the unauthenticated PHI/contact leak.

Default posture must be safe: the developer-only list endpoints
(GET /api/feedback, GET /api/cases/) are disabled unless an admin key is
configured, and feedback must not persist the client IP.
"""
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import cases, feedback
from app.config import settings


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "admin_api_key", "", raising=False)
    monkeypatch.setattr(settings, "privacy_mode", False, raising=False)
    monkeypatch.setattr(settings, "feedback_file", str(tmp_path / "fb.jsonl"), raising=False)
    app = FastAPI()
    app.include_router(cases.router, prefix="/api/cases")
    app.include_router(feedback.router)
    return TestClient(app)


def test_feedback_list_disabled_without_admin_key(client):
    assert client.get("/api/feedback").status_code == 404


def test_cases_list_disabled_without_admin_key(client):
    assert client.get("/api/cases/").status_code == 404


def test_feedback_list_requires_matching_key_when_configured(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "admin_api_key", "s3cret", raising=False)
    monkeypatch.setattr(settings, "feedback_file", str(tmp_path / "fb.jsonl"), raising=False)
    app = FastAPI()
    app.include_router(feedback.router)
    c = TestClient(app)
    assert c.get("/api/feedback").status_code == 401
    assert c.get("/api/feedback", headers={"X-Admin-Key": "wrong"}).status_code == 401
    assert c.get("/api/feedback", headers={"X-Admin-Key": "s3cret"}).status_code == 200


def test_feedback_does_not_store_client_ip(client, tmp_path):
    r = client.post("/api/feedback", json={"message": "great tool", "contact": "x@y.com"})
    assert r.status_code == 200
    entries = [
        json.loads(line)
        for line in (tmp_path / "fb.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert entries and all("client_ip" not in e for e in entries)
