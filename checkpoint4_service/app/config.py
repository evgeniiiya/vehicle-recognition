import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from sqlalchemy import URL


class Settings(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    database_url: str | URL
    jwt_secret: SecretStr = Field(min_length=32)
    admin_username: str = Field(min_length=1)
    admin_password: SecretStr = Field(min_length=12)
    model_dir: Path = Path("artifacts/resnet18")


def database_url() -> str | URL:
    if override := os.environ.get("DATABASE_URL"):
        return override
    return URL.create(
        "postgresql+psycopg",
        username=os.getenv("POSTGRES_USER", "car_app"),
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.getenv("POSTGRES_HOST", "db"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "car_classifier"),
    )


def load_settings() -> Settings:
    return Settings(
        database_url=database_url(),
        jwt_secret=os.environ["JWT_SECRET"],
        admin_username=os.environ["ADMIN_USERNAME"],
        admin_password=os.environ["ADMIN_PASSWORD"],
        model_dir=Path(os.getenv("MODEL_DIR", "artifacts/resnet18")),
    )
