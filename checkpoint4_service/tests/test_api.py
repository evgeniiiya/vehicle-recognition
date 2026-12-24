from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, text

from app.config import Settings
from app.main import create_app


def photo(kind: str) -> bytes:
    a = np.zeros((128, 128), dtype=np.uint8)
    if kind == "horizontal":
        a[17:115:8, :] = 250
    else:
        a[:, 17:115:8] = 250
    out = BytesIO()
    Image.fromarray(a).save(out, format="PNG")
    return out.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    db_url = f"sqlite:///{(tmp_path / 'db.sqlite3').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", db_url)
    command.upgrade(Config("alembic.ini"), "head")
    settings = Settings(
        database_url=db_url,
        jwt_secret="a-test-secret-longer-than-thirty-two-characters",
        admin_username="admin",
        admin_password="test-password-local",
        model_dir=Path("artifacts/resnet18"),
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def submit(client: TestClient, pattern: str):
    return client.post("/forward", files={"image": ("car.png", photo(pattern), "image/png")})


def test_info_and_health(client):
    response = client.get("/info")
    assert response.status_code == 200
    data = response.json()
    assert data["model"] == "ResNet-18 + LogReg"
    assert data["classes"] == [
        "Хэтчбек", "Кабриолет", "Купе", "Седан", "Универсал",
        "Внедорожник / кроссовер / пикап", "Минивэн",
    ]
    assert data["class_codes"] == [
        "compact", "convertible", "coupe", "sedan", "station_wagon", "suv_pickup", "van",
    ]
    assert client.get("/health").json() == {"status": "ok"}


def test_migration_preserves_hog(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'old.sqlite3').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", url)
    config = Config("alembic.ini")
    command.upgrade(config, "0001_predictions")
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO predictions (body_type) VALUES ('van')"))
    command.upgrade(config, "head")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT body_type, model FROM predictions")).one() == (
            "van", "HOG + LogisticRegression"
        )
    engine.dispose()


def test_validation_and_invalid_image(client):
    assert client.post("/forward").status_code == 422
    assert client.get("/history", params={"limit": 0}).status_code == 422
    assert client.post(
        "/forward", files={"image": ("bad.png", b"bad", "image/png")}
    ).status_code == 400
    assert client.get("/history").json()["total"] == 0


def test_prediction_filter_and_pagination(client):
    assert submit(client, "vertical").json() == {"body_type": "Седан", "body_type_code": "sedan"}
    assert submit(client, "horizontal").json() == {"body_type": "Купе", "body_type_code": "coupe"}
    assert submit(client, "vertical").json() == {"body_type": "Седан", "body_type_code": "sedan"}
    params = {"body_type": "sedan", "limit": 1}
    first = client.get("/history", params=params).json()
    second = client.get("/history", params={**params, "offset": 1}).json()
    assert first["items"][0]["model"] == "ResNet-18 + LogReg"
    assert first["total"] == second["total"] == 2
    assert len(first["items"]) == len(second["items"]) == 1
    assert first["items"][0]["body_type"] == second["items"][0]["body_type"] == "Седан"
    assert first["items"][0]["body_type_code"] == "sedan"
    assert client.get("/history", params={"body_type": "седан", "limit": 1}).json() == first
    assert first["items"][0]["id"] > second["items"][0]["id"]


def test_jwt_and_delete(client):
    assert submit(client, "horizontal").status_code == 200
    assert client.delete("/history").status_code == 401
    assert client.delete("/history", headers={"Authorization": "Bearer invalid"}).status_code == 401
    assert client.post(
        "/auth/token", json={"username": "admin", "password": "no"}
    ).status_code == 401
    assert client.get("/history").json()["total"] == 1
    response = client.post(
        "/auth/token", json={"username": "admin", "password": "test-password-local"}
    )
    assert response.status_code == 200
    token = response.json()["access_token"]
    assert client.delete(
        "/history", headers={"Authorization": f"Bearer {token}"}
    ).json() == {"deleted": 1}
    assert client.get("/history").json()["total"] == 0
