import pandas as pd
import pytest
from fastapi.testclient import TestClient

from education_wage_signaling.api import create_app


@pytest.fixture
def client(wage_table):
    return TestClient(create_app(df=wage_table))


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_positive_premium_for_bachelors(client):
    r = client.post("/predict", json={"education": "bachelors_degree", "year": 2000, "group": "all"})
    assert r.status_code == 200
    body = r.json()
    assert body["premium_vs_high_school_pct"] > 0
    assert body["trend_r2"] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
    "payload",
    [
        {"education": "phd", "year": 2000},
        {"education": "bachelors_degree", "year": 1960},
        {"education": "bachelors_degree", "year": 2030},
        {"education": "bachelors_degree", "year": "2000"},
        {"education": "bachelors_degree", "year": 2000, "group": "unknown"},
        {"education": "bachelors_degree", "year": 2000, "extra": 1},
        {"year": 2000},
    ],
)
def test_predict_malformed_input_is_422(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_non_json_body_is_422(client):
    r = client.post("/predict", content=b"not json", headers={"content-type": "application/json"})
    assert r.status_code == 422
