"""Share links and 3D annotations.

A twin nobody can share is a demo, not a product.  Share tokens are
HMAC-signed and expiring (no database lookup needed to reject a forged or
stale link), and annotations are validated, categorised 3D pins that the
viewer and API both understand.
"""
from __future__ import annotations

import hashlib
import hmac
import time
import uuid

ANNOTATION_CATEGORIES = {"building", "road", "tree", "damage", "utility",
                         "encroachment", "flood", "note"}


def make_share_token(job_id: str, secret: str, ttl_days: float = 30,
                     now: float | None = None) -> str:
    expiry = int((now if now is not None else time.time()) + ttl_days * 86400)
    payload = f"{job_id}.{expiry}"
    signature = hmac.new(secret.encode(), payload.encode(),
                         hashlib.sha256).hexdigest()[:32]
    return f"{payload}.{signature}"


def verify_share_token(token: str, secret: str,
                       now: float | None = None) -> str | None:
    """Return the job id if the token is genuine and unexpired, else None."""
    try:
        job_id, expiry_text, signature = token.rsplit(".", 2)
        expiry = int(expiry_text)
    except (ValueError, AttributeError):
        return None
    expected = hmac.new(secret.encode(), f"{job_id}.{expiry}".encode(),
                        hashlib.sha256).hexdigest()[:32]
    if not hmac.compare_digest(signature, expected):
        return None
    if expiry < (now if now is not None else time.time()):
        return None
    return job_id


def make_annotation(x: float, y: float, z: float, label: str,
                    category: str = "note", author: str = "agent") -> dict:
    label = label.strip()
    if not label or len(label) > 200:
        raise ValueError("annotation label must be 1-200 characters")
    if category not in ANNOTATION_CATEGORIES:
        raise ValueError(
            f"category must be one of {sorted(ANNOTATION_CATEGORIES)}")
    return {
        "id": uuid.uuid4().hex[:12],
        "position": [float(x), float(y), float(z)],
        "label": label,
        "category": category,
        "author": author,
        "created_at": time.time(),
    }
