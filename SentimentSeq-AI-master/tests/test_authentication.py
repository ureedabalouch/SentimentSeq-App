import os
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import jwt
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import HTTPException

from app.services import authentication


ISSUER = "https://example-project.supabase.co/auth/v1"


class MockJWKSClient:
    def __init__(self, public_key: object) -> None:
        self.signing_key = SimpleNamespace(
            key=public_key,
            algorithm_name="ES256",
        )

    def get_signing_key_from_jwt(self, token: str) -> SimpleNamespace:
        return self.signing_key


class AuthenticationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.private_key = ec.generate_private_key(ec.SECP256R1())
        cls.public_key = cls.private_key.public_key()

    def setUp(self) -> None:
        settings = authentication.SupabaseAuthSettings(
            issuer=ISSUER,
            jwks_url=f"{ISSUER}/.well-known/jwks.json",
        )
        self.settings_patcher = patch.object(
            authentication, "_get_auth_settings", return_value=settings
        )
        self.jwks_patcher = patch.object(
            authentication,
            "_get_jwks_client",
            return_value=MockJWKSClient(self.public_key),
        )
        self.settings_patcher.start()
        self.jwks_patcher.start()
        self.addCleanup(self.settings_patcher.stop)
        self.addCleanup(self.jwks_patcher.stop)

    def _make_token(self, **overrides: object) -> str:
        now = datetime.now(timezone.utc)
        claims: dict[str, object] = {
            "sub": "71d1bc57-3501-4f4f-9f3f-7c54e2562339",
            "iss": ISSUER,
            "aud": "authenticated",
            "role": "authenticated",
            "iat": now,
            "exp": now + timedelta(minutes=5),
        }
        claims.update(overrides)
        return jwt.encode(
            claims,
            self.private_key,
            algorithm="ES256",
            headers={"kid": "test-key"},
        )

    def _assert_unauthorized(self, token: str) -> None:
        with self.assertRaises(HTTPException) as raised:
            authentication.verify_access_token(token)
        self.assertEqual(raised.exception.status_code, 401)
        self.assertNotIn(token, raised.exception.detail)

    def test_missing_bearer_token_is_rejected(self) -> None:
        with self.assertRaises(HTTPException) as raised:
            authentication.get_current_user(None)
        self.assertEqual(raised.exception.status_code, 401)
        self.assertEqual(raised.exception.headers["WWW-Authenticate"], "Bearer")

    def test_malformed_token_is_rejected(self) -> None:
        self._assert_unauthorized("not-a-jwt")

    def test_expired_token_is_rejected(self) -> None:
        expired = datetime.now(timezone.utc) - timedelta(minutes=1)
        self._assert_unauthorized(self._make_token(exp=expired))

    def test_incorrect_issuer_is_rejected(self) -> None:
        self._assert_unauthorized(
            self._make_token(iss="https://attacker.example/auth/v1")
        )

    def test_incorrect_audience_is_rejected(self) -> None:
        self._assert_unauthorized(self._make_token(aud="other"))

    def test_unsupported_algorithm_is_rejected(self) -> None:
        payload = {
            "sub": "71d1bc57-3501-4f4f-9f3f-7c54e2562339",
            "iss": ISSUER,
            "aud": "authenticated",
            "role": "authenticated",
            "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
        }
        token = jwt.encode(payload, key="", algorithm="none")
        self._assert_unauthorized(token)

    def test_valid_token_returns_verified_claims(self) -> None:
        token = self._make_token(email="user@example.com")
        claims = authentication.verify_access_token(token)
        self.assertEqual(claims["sub"], "71d1bc57-3501-4f4f-9f3f-7c54e2562339")
        self.assertEqual(claims["email"], "user@example.com")
        self.assertEqual(claims["role"], "authenticated")

    def test_jwks_url_is_derived_from_supabase_url(self) -> None:
        self.settings_patcher.stop()
        self.jwks_patcher.stop()
        authentication._get_auth_settings.cache_clear()
        self.addCleanup(authentication._get_auth_settings.cache_clear)
        with (
            patch.object(authentication, "load_dotenv") as load_dotenv,
            patch.dict(os.environ, {"SUPABASE_URL": "https://project.supabase.co/"}),
        ):
            settings = authentication._get_auth_settings()

        load_dotenv.assert_called_once_with(
            dotenv_path=authentication._PROJECT_ROOT / ".env",
            override=False,
        )
        self.assertEqual(settings.issuer, "https://project.supabase.co/auth/v1")
        self.assertEqual(
            settings.jwks_url,
            "https://project.supabase.co/auth/v1/.well-known/jwks.json",
        )


if __name__ == "__main__":
    unittest.main()
