
from fastapi.testclient import TestClient

from app.main import app
from app.services.authentication import get_current_user


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/api")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to SentimentSeq AI API",
        "status": "running",
    }


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_auth_endpoint_without_token():
    response = client.get("/auth-test")

    assert response.status_code == 401


def test_auth_endpoint_with_invalid_token():
    response = client.get(
        "/auth-test",
        headers={"Authorization": "Bearer invalid-token"},
    )

    assert response.status_code == 401


def test_auth_endpoint_with_valid_user():
    def mock_current_user():
        return {
            "sub": "test-user-123",
            "role": "authenticated",
        }

    app.dependency_overrides[get_current_user] = mock_current_user

    try:
        response = client.get("/auth-test")

        assert response.status_code == 200
        assert response.json() == {
            "message": "Authentication successful",
            "user_id": "test-user-123",
            "role": "authenticated",
        }
    finally:
        app.dependency_overrides.clear()
