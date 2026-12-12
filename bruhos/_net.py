"""Small network helpers shared by brains and bodies."""

from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit


def is_loopback(host: str | None) -> bool:
    host = (host or "").strip("[]").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def require_secure(url: str, what: str, allow_insecure: bool = False) -> None:
    """Refuse to send a credential over plain http/ws to anything but this machine."""
    u = urlsplit((url or "").strip())
    if u.scheme in ("https", "wss"):
        return
    if not allow_insecure and (u.scheme not in ("http", "ws") or not is_loopback(u.hostname)):
        raise ValueError(f"refusing to send {what} in cleartext to {u.scheme or '<missing>'}://{u.hostname}; use "
                         f"{'wss' if u.scheme == 'ws' else 'https'}, a loopback address or an SSH tunnel "
                         "(or set allow_insecure=True if this network is trusted)")
