"""Integration tests for QueryBridge Flask API endpoints."""

import pytest

from app import create_app


@pytest.fixture()
def client():
    flask_app = create_app()
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as test_client:
        yield test_client


def test_index_route(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"QueryBridge" in resp.data


def test_health_route(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["faq_count"] >= 100


def test_chat_success(client):
    resp = client.post("/chat", json={"message": "How do I apply for admission?"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["matched"] is True
    assert data["faq_id"] == "ADM001"
    assert data["category"] == "Admissions"
    assert isinstance(data["answer"], str) and len(data["answer"]) > 0
    assert isinstance(data["similarity"], float)


def test_chat_fallback(client):
    resp = client.post(
        "/chat", json={"message": "How do I bake a pepperoni pizza?"}
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["matched"] is False
    assert data["faq_id"] is None
    assert data["category"] is None


def test_chat_invalid_json(client):
    resp = client.post(
        "/chat", data="{invalid-json", content_type="application/json"
    )
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_chat_wrong_content_type(client):
    resp = client.post("/chat", data="message=hello", content_type="text/plain")
    assert resp.status_code == 400
    assert "error" in resp.get_json()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": None},
        {"message": 123},
        {"message": ""},
        {"message": "   \t\n  "},
        {"message": "a" * 1001},
    ],
)
def test_chat_invalid_message_inputs(client, payload):
    resp = client.post("/chat", json=payload)
    assert resp.status_code == 400
    data = resp.get_json()
    assert "error" in data
