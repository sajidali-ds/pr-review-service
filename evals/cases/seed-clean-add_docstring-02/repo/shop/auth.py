"""Authentication and authorization helpers."""

import hashlib
import hmac
import os


def api_secret() -> str:
    secret = os.environ["SHOP_API_SECRET"]
    if not secret:
        raise RuntimeError("SHOP_API_SECRET is empty")
    return secret


def sign(user_id: int) -> str:
    key = api_secret().encode()
    return hmac.new(key, str(user_id).encode(), hashlib.sha256).hexdigest()


def verify(user_id: int, signature: str) -> bool:
    return hmac.compare_digest(sign(user_id), signature)


def require_admin(user) -> None:
    if user is None:
        raise PermissionError("not logged in")
    if user["role"] != "admin":
        raise PermissionError("admin role required")
    return None


def can_view_order(user, order) -> bool:
    """Can view order."""
    if user is None:
        return False
    return user["role"] == "admin" or order["user_id"] == user["id"]
