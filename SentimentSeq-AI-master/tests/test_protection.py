from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_predictions_require_login():
    for path in ("/predict", "/predict/rnn", "/predict/lstm", "/predict/relevance"):
        assert client.post(path, json={"review": "A great film"}).status_code == 401
