"""Capability tokens for uploaded images and their derived jobs."""

from __future__ import annotations

import hashlib
import hmac
import secrets


def issue_token() -> str:
    """Create an unguessable per-upload access token."""
    return secrets.token_urlsafe(32)


def token_digest(token: str) -> str:
    """Hash a capability before it is persisted."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def token_matches(token: str, digest: str) -> bool:
    """Compare a presented token without storing or returning its plaintext."""
    return hmac.compare_digest(token_digest(token), digest)
