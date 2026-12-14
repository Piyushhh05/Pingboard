"""Webhook safety: refuse URLs that point our servers at internal addresses (SSRF)."""
import ipaddress
import socket
from urllib.parse import urlparse

from . import config


def safe_webhook(url: str) -> bool:
    if config.ALLOW_LOCAL_WEBHOOKS:
        return url.startswith(("http://", "https://"))
    u = urlparse(url)
    if u.scheme != "https" or not u.hostname:
        return False
    try:
        return all(ipaddress.ip_address(i[4][0]).is_global for i in socket.getaddrinfo(u.hostname, 443))
    except (OSError, ValueError):
        return False
