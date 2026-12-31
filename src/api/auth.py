"""API-key role-based access control.

Roles: ``collaborator`` < ``manager`` < ``ml`` < ``admin``.

Dev mode (``api.auth_required: false``, default): requests without a key get
``collaborator`` role — enough for the demo UI. Production: set
``RECSYS_AUTH_REQUIRED=1`` and provision keys via env ``RECSYS_API_KEYS``
(format ``key1:manager,key2:ml``) or ``api.keys`` in config.yaml.

SSO/OIDC integration point: replace ``_role_for`` with JWT validation — the
dependency interface stays identical.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException

ROLE_RANK = {"collaborator": 0, "manager": 1, "ml": 2, "admin": 3}


def _keys_from_config(cfg: dict) -> dict[str, str]:
    return dict(cfg.get("api", {}).get("keys", {}))


def _keys_from_env() -> dict[str, str]:
    raw = os.environ.get("RECSYS_API_KEYS", "")
    out = {}
    for pair in raw.split(","):
        if ":" in pair:
            k, r = pair.strip().split(":", 1)
            out[k.strip()] = r.strip()
    return out


def _auth_required(cfg: dict) -> bool:
    return bool(cfg.get("api", {}).get("auth_required")) or \
        os.environ.get("RECSYS_AUTH_REQUIRED", "") == "1"


def _role_for(cfg: dict, key: str | None) -> str:
    if not key:
        if _auth_required(cfg):
            raise HTTPException(401, "missing API key")
        return "collaborator"
    keys = {**_keys_from_config(cfg), **_keys_from_env()}
    role = keys.get(key)
    if role is None:
        raise HTTPException(403, "invalid API key")
    return role


def require_role(cfg: dict, min_role: str):
    """FastAPI dependency factory: enforces minimum role."""
    def dep(x_api_key: str | None = Header(default=None)) -> str:
        role = _role_for(cfg, x_api_key)
        if ROLE_RANK[role] < ROLE_RANK[min_role]:
            raise HTTPException(403, f"requires role >= {min_role}")
        return role
    return dep


def role_dependency(cfg: dict):
    """FastAPI dependency factory returning the caller's role.

    Only rejects when ``api.auth_required`` is on; otherwise unauthenticated
    callers get ``collaborator`` (dev/demo mode).
    """
    def dep(x_api_key: str | None = Header(default=None)) -> str:
        return _role_for(cfg, x_api_key)
    return dep


def guard(cfg: dict, role: str, min_role: str) -> None:
    """Enforce ``min_role`` only when authentication is switched on —
    in dev mode (auth_required=false) endpoints stay open for the UI."""
    if _auth_required(cfg) and ROLE_RANK[role] < ROLE_RANK[min_role]:
        raise HTTPException(403, f"requires role >= {min_role} (auth enabled)")


@dataclass
class Principal:
    role: str
