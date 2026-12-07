"""Small network helpers shared by brains and bodies."""

from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit


def is_loopback(host: str | None) -> bool:
    host = (host or "").strip("[]").lower()
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    # An IPv4-mapped IPv6 address (::ffff:127.0.0.1) is the IPv4 address it
    # maps; ipaddress does not call the mapped form loopback.
    mapped = getattr(ip, "ipv4_mapped", None)
    return (mapped or ip).is_loopback


def require_secure(url: str, what: str, allow_insecure: bool = False) -> None:
    """Refuse to send a credential over plain http/ws to anything but this machine."""
    u = urlsplit(url)
    if u.scheme in ("http", "ws") and not is_loopback(u.hostname) and not allow_insecure:
        raise ValueError(f"refusing to send {what} in cleartext to {u.scheme}://{u.hostname}; use "
                         f"{'https' if u.scheme == 'http' else 'wss'}, a loopback address or an SSH tunnel "
                         "(or set allow_insecure=True if this network is trusted)")
