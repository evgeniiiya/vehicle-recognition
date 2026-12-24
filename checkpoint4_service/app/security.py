from datetime import datetime, timedelta, timezone
from secrets import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import Settings
from app.schemas import Credentials

bearer = HTTPBearer(
    scheme_name="JWT",
    description="Получите access_token в POST /auth/token и вставьте его в Authorize.",
    bearerFormat="JWT",
    auto_error=False,
)
issuer = "car-body-classifier"


def unauthorized() -> HTTPException:
    return HTTPException(
        401, "Неверные учётные данные или токен", headers={"WWW-Authenticate": "Bearer"}
    )


def issue_token(credentials: Credentials, settings: Settings) -> str:
    name_ok = compare_digest(
        credentials.username.encode(), settings.admin_username.encode()
    )
    password_ok = compare_digest(
        credentials.password.get_secret_value().encode(),
        settings.admin_password.get_secret_value().encode(),
    )
    if not (name_ok and password_ok):
        raise unauthorized()
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {"sub": settings.admin_username, "iss": issuer, "iat": now,
         "exp": now + timedelta(minutes=30)},
        settings.jwt_secret.get_secret_value(),
        algorithm="HS256",
    )


def require_admin(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> str:
    settings = request.app.state.settings
    if credentials is None:
        raise unauthorized()
    try:
        payload = jwt.decode(
            credentials.credentials,
            settings.jwt_secret.get_secret_value(),
            algorithms=["HS256"],
            issuer=issuer,
            options={"require": ["sub", "iss", "iat", "exp"]},
        )
    except jwt.InvalidTokenError as exc:
        raise unauthorized() from exc
    if payload["sub"] != settings.admin_username:
        raise HTTPException(403, "Недостаточно прав")
    return settings.admin_username
