"""Visitor country, without sending the address to another service.

``lookup_country`` is the seam for an offline, on-server lookup. It returns
None until that lookup exists, which is the same result as a failed lookup.
"""
import ipaddress
from typing import Optional


def _looks_like_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


def _client_ip(forwarded_for: str | None, remote_addr: str | None,
               cf_connecting_ip: str | None = None) -> str | None:
    """The visitor address, not a client-supplied earlier hop.

    Cloudflare overwrites CF-Connecting-IP, so that wins when the request came
    through Cloudflare. Otherwise the rightmost valid X-Forwarded-For entry is
    the one Render appended. The leftmost entry is whatever the visitor sent.
    """
    cf = (cf_connecting_ip or "").strip()
    if _looks_like_ip(cf):
        return cf
    parts = [part.strip() for part in (forwarded_for or "").split(",") if part.strip()]
    for candidate in reversed(parts):
        if _looks_like_ip(candidate):
            return candidate
    if remote_addr and _looks_like_ip(remote_addr):
        return remote_addr
    return None


def _is_public(ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip)
        return not (addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved)
    except ValueError:
        return False


def lookup_country(ip: str | None) -> Optional[str]:
    """Return the country for a public address, or None when it is unknown.

    This does not contact a location service. An offline lookup can replace
    the return below. Callers already treat None as unknown.
    """
    if not ip or not _is_public(ip):
        return None
    return None


def extract_and_lookup(
    forwarded_for: str | None, remote_addr: str | None, cf_connecting_ip: str | None = None,
) -> tuple[Optional[str], Optional[str]]:
    """Returns (ip, country). Country is None until an on-server lookup is added."""
    ip = _client_ip(forwarded_for, remote_addr, cf_connecting_ip)
    return (ip, lookup_country(ip))
