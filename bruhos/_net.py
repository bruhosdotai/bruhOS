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
        pass
    # Short dotted-decimal IPv4 (127.1, 127.0.1): the last part spans the
    # remaining bytes (3 for a.b, 2 for a.b.c), hence the 5 - len(parts) bound.
    # ipaddress rejects it, but the
    # resolver urllib/websockets use maps it onto 127.0.0.0/8, so it is loopback.
    # Decimal only, no leading zeros: hex/octal/single-integer forms stay refused.
    parts = host.split(".")
    if len(parts) not in (2, 3):
        return False
    if not all(p.isascii() and p.isdigit() and len(p) <= 8
               and (p == "0" or not p.startswith("0")) for p in parts):
        return False
    nums = [int(p) for p in parts]
    return (nums[0] == 127 and all(n <= 255 for n in nums[:-1])
            and nums[-1] < 256 ** (5 - len(parts)))


def require_secure(url: str, what: str, allow_insecure: bool = False) -> None:
    """Refuse to send a credential over plain http/ws to anything but this machine."""
    u = urlsplit(url)
    if u.scheme in ("http", "ws") and not is_loopback(u.hostname) and not allow_insecure:
        raise ValueError(f"refusing to send {what} in cleartext to {u.scheme}://{u.hostname}; use "
                         f"{'https' if u.scheme == 'http' else 'wss'}, a loopback address or an SSH tunnel "
                         "(or set allow_insecure=True if this network is trusted)")
