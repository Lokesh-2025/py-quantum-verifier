"""Read-only client for the public calibration-history database (plain HTTPS, no libsql).

The default credentials below are a *public, read-only* token for the shared
history database; override with TURSO_DATABASE_URL / TURSO_AUTH_TOKEN. Writes
are never issued from this module.
"""
from __future__ import annotations

from ._env import env

import os

PUBLIC_URL = "libsql://quantum-device-history-lokesh-2025.aws-us-east-1.turso.io"
PUBLIC_READONLY_TOKEN = (
    "eyJhbGciOiJFZERTQSIsInR5cCI6IkpXVCJ9.eyJhIjoicm8iLCJpYXQiOjE3OTU4MjA5NDAsImlkIjoiMDFhMDU1NmUtZmEwMS03OWYwLTllNTYtZjA3ZWQzMDYyMGQ1Iiwia2lkIjoiN3JSb19ycWdLS1ZPbHd6U2RnTzNMWm9UaW9nY2xXQkhzSHlfWG9tWW9UVSIsInJpZCI6ImM4MGFkMDNlLTY5NzctNGY0OS1iMDA4LTNlOTNjNzg3N2I1NiJ9."
    "OOxQnSsnB7-rOGWKG8e4d5D_UOYoBQfKq07XoPkTS7R1hc317lp2xKGHiDTaxBKtzcG1DZvGcqxcrYTWdXGiDw"
)
DEFAULT_TIMEOUT_S = 12


class RemoteUnavailable(RuntimeError):
    """No internet, or the remote database could not be queried."""


def _cell(c):
    t, v = c.get("type"), c.get("value")
    if t == "null":
        return None
    if t == "integer":
        return int(v)
    if t == "float":
        return float(v)
    return v


def _arg(v):
    if v is None:
        return {"type": "null"}
    if isinstance(v, bool):
        return {"type": "integer", "value": str(int(v))}
    if isinstance(v, int):
        return {"type": "integer", "value": str(v)}
    if isinstance(v, float):
        return {"type": "float", "value": v}
    return {"type": "text", "value": str(v)}


def execute(sql: str, params: tuple = (), *, timeout: float = DEFAULT_TIMEOUT_S) -> list[tuple]:
    """Run one read statement; return rows as tuples. Raises RemoteUnavailable on any failure."""
    import requests  # local import keeps module import free of side effects

    url = env("TURSO_DATABASE_URL", PUBLIC_URL).replace("libsql://", "https://")
    token = env("TURSO_AUTH_TOKEN", PUBLIC_READONLY_TOKEN)
    try:
        resp = requests.post(
            f"{url}/v2/pipeline",
            headers={"Authorization": f"Bearer {token}"},
            json={"requests": [{"type": "execute", "stmt": {"sql": sql, "args": [_arg(p) for p in params]}},
                               {"type": "close"}]},
            timeout=timeout,
        )
        resp.raise_for_status()
        result = resp.json()["results"][0]
    except Exception as e:  # network, TLS, HTTP, JSON
        raise RemoteUnavailable(f"calibration database unreachable: {e}") from e
    if result["type"] == "error":
        raise RemoteUnavailable(f"calibration database error: {result['error']['message']}")
    return [tuple(_cell(c) for c in row) for row in result["response"]["result"]["rows"]]


def columns(table: str) -> list[str]:
    return [r[1] for r in execute(f"PRAGMA table_info({table})")]
