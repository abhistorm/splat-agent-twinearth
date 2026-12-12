"""API keys + share links (hashed at rest, shown once)."""
from __future__ import annotations

import hashlib
import secrets


def new_api_key() -> tuple[str, str]:
    """Returns (key_to_show_user_once, sha256_hash_to_store)."""
    key = "sa_" + secrets.token_urlsafe(24)
    return key, hash_key(key)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def verify_key(key: str, stored_hash: str) -> bool:
    return secrets.compare_digest(hash_key(key), stored_hash)


def new_share_token() -> str:
    return secrets.token_urlsafe(16)
