import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import jwt
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt.exceptions import (
    InvalidTokenError,
    PyJWKClientConnectionError,
    PyJWKClientError,
)


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ALLOWED_ALGORITHMS = frozenset({"ES256", "RS256"})
_AUTHENTICATED_AUDIENCE = "authenticated"
_AUTHENTICATED_ROLE = "authenticated"


@dataclass(frozen=True)
class SupabaseAuthSettings:
    issuer: str
    jwks_url: str


@lru_cache(maxsize=1)
def _get_auth_settings() -> SupabaseAuthSettings:
    load_dotenv(dotenv_path=_PROJECT_ROOT / ".env", override=False)
    supabase_url = os.getenv("SUPABASE_URL")
    if not supabase_url:
        raise RuntimeError("SUPABASE_URL must be configured for authentication.")

    parsed_url = urlsplit(supabase_url)
    is_local_http = (
        parsed_url.scheme == "http"
        and parsed_url.hostname in {"localhost", "127.0.0.1", "::1"}
    )
    if (
        (parsed_url.scheme != "https" and not is_local_http)
        or not parsed_url.hostname
        or parsed_url.username is not None
        or parsed_url.password is not None
        or parsed_url.path not in ("", "/")
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise RuntimeError(
            "SUPABASE_URL must be an HTTPS project URL "
            "(HTTP is allowed only for loopback development)."
        )

    project_origin = f"{parsed_url.scheme}://{parsed_url.netloc}"
    issuer = f"{project_origin}/auth/v1"
    return SupabaseAuthSettings(
        issuer=issuer,
        jwks_url=f"{issuer}/.well-known/jwks.json",
    )


@lru_cache(maxsize=1)
def _get_jwks_client() -> jwt.PyJWKClient:
    settings = _get_auth_settings()
    return jwt.PyJWKClient(
        settings.jwks_url,
        cache_keys=False,
        cache_jwk_set=True,
        lifespan=300,
        timeout=5,
    )


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing bearer token.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def verify_access_token(token: str) -> dict[str, Any]:
    if not isinstance(token, str) or not token:
        raise _unauthorized()

    try:
        header = jwt.get_unverified_header(token)
    except InvalidTokenError:
        raise _unauthorized() from None

    algorithm = header.get("alg")
    if algorithm not in _ALLOWED_ALGORITHMS:
        raise _unauthorized()

    try:
        signing_key = _get_jwks_client().get_signing_key_from_jwt(token)
    except PyJWKClientConnectionError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication key service is unavailable.",
        ) from None
    except PyJWKClientError:
        raise _unauthorized() from None

    if signing_key.algorithm_name != algorithm:
        raise _unauthorized()

    settings = _get_auth_settings()
    try:
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=[algorithm],
            issuer=settings.issuer,
            audience=_AUTHENTICATED_AUDIENCE,
            options={"require": ["exp", "iss", "aud", "sub"]},
        )
    except InvalidTokenError:
        raise _unauthorized() from None

    if claims.get("role") != _AUTHENTICATED_ROLE:
        raise _unauthorized()

    return claims


_bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> dict[str, Any]:
    if (
        credentials is None
        or credentials.scheme.casefold() != "bearer"
        or not credentials.credentials
    ):
        raise _unauthorized()

    return verify_access_token(credentials.credentials)
