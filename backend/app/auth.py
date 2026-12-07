"""JWT authentication, bcrypt password hashing, and strict doctor-only RBAC dependencies."""

from __future__ import annotations

import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

bearer_scheme = HTTPBearer(auto_error=False)
_EPHEMERAL_SECRET = secrets.token_hex(32)


def _jwt_secret() -> str:
    return os.environ.get("JWT_ACCESS_SECRET") or _EPHEMERAL_SECRET


def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt(rounds=10)).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))


def is_valid_medical_license(license_id: str) -> bool:
    return bool(re.match(r"^[A-Z]{2,5}-\d{4,10}$", license_id.strip(), re.IGNORECASE))


def create_access_token(user_payload: Dict[str, Any], expires_minutes: int = 15) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        **user_payload,
        "type": "access",
        "iat": now,
        "exp": now + timedelta(minutes=expires_minutes),
    }
    return jwt.encode(payload, _jwt_secret(), algorithm="HS256")


def decode_access_token(token: str) -> Dict[str, Any]:
    try:
        decoded = jwt.decode(token, _jwt_secret(), algorithms=["HS256"])
        if decoded.get("type") != "access":
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token type.")
        return decoded
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
        ) from exc


def require_authenticated(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> Dict[str, Any]:
    """Dependency enforcing valid Bearer JWT (401 Unauthorized if missing/invalid)."""
    if creds is None or not creds.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    return decode_access_token(creds.credentials)


def require_doctor(user: Dict[str, Any] = Depends(require_authenticated)) -> Dict[str, Any]:
    """Dependency strictly gating clinician-only endpoints (403 Forbidden for non-doctors)."""
    if user.get("role") != "doctor":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Verified doctor role required for clinical decision support.",
        )
    return user
