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


def parse_allow_insecure(value: object) -> bool:
    """Validate an ``allow_insecure`` config value: a real bool, nothing else.

    A quoted ``allow_insecure = "false"`` in TOML is a string, and every
    non-empty string is truthy, so truthiness checks treated it as opting
    IN to cleartext credentials -- the opposite of what the operator wrote.
    """
    if not isinstance(value, bool):
        raise ValueError(f"allow_insecure must be true or false, got {value!r}")
    return value


def require_secure(url: str, what: str, allow_insecure: bool = False) -> None:
    """Refuse to send a credential over plain http/ws to anything but this machine."""
    allow = parse_allow_insecure(allow_insecure)
    u = urlsplit(url)
    if u.scheme in ("http", "ws") and not is_loopback(u.hostname) and not allow:
        raise ValueError(f"refusing to send {what} in cleartext to {u.scheme}://{u.hostname}; use "
                         f"{'https' if u.scheme == 'http' else 'wss'}, a loopback address or an SSH tunnel "
                         "(or set allow_insecure=True if this network is trusted)")
