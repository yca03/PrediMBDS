from fastapi.testclient import TestClient

import train
from app import app

client = TestClient(app)


def test_version() -> None:
    response = client.get("/version")
    assert response.status_code == 200
    assert "version" in response.json()


def test_predict_shape_and_status() -> None:
    train.main()
    response = client.post("/predict", json={"features": [0.1, -0.2, 0.3, 0.4]})
    assert response.status_code == 200
    assert "prediction" in response.json()


def test_predict_invalid_payload() -> None:
    response = client.post("/predict", json={"features": "invalid"})
    assert response.status_code == 422
