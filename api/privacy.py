"""Helpers for privacy: query normalization, redaction, and daily salted IP hashes."""

from __future__ import annotations

import hashlib
import ipaddress
import re
import unicodedata
from datetime import UTC, datetime

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Phone numbers: 7 or more digits, allowing spaces, dashes, dots and parentheses.
PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{5,}\d(?!\w)")
KEYLIKE = [
    re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}\b"),
    re.compile(r"\b[A-Fa-f0-9]{32,}\b"),
]


def normalize_query(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.casefold()
    return " ".join(text.split())


def redact(text: str) -> str:
    if not text:
        return text
    text = EMAIL.sub("[email]", text)
    for pattern in KEYLIKE:
        text = pattern.sub("[key]", text)

    def phone(match: re.Match) -> str:
        digits = sum(ch.isdigit() for ch in match.group(0))
        return "[phone]" if digits >= 7 else match.group(0)

    return PHONE.sub(phone, text)


def rate_limit_ip(ip: str) -> str:
    """Group IPv6 addresses by their /64 prefix, which one user usually controls."""
    try:
        addr = ipaddress.ip_address(ip.strip())
    except ValueError:
        return ip
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return str(addr.ipv4_mapped)
        return str(ipaddress.ip_network(f"{addr}/64", strict=False).network_address) + "/64"
    return str(addr)


def hash_ip(ip: str, salt: str, day: str | None = None) -> str:
    """Daily salted hash of an IP address. The raw IP is never stored."""
    day = day or datetime.now(UTC).strftime("%Y-%m-%d")
    return hashlib.sha256(f"{salt}|{day}|{rate_limit_ip(ip)}".encode()).hexdigest()


def client_ip(headers) -> str:
    forwarded = headers.get("x-forwarded-for") or headers.get("X-Forwarded-For") or ""
    if forwarded:
        return forwarded.split(",")[0].strip()
    return headers.get("x-real-ip") or "unknown"
