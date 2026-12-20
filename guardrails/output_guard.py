"""Output guardrail (Part D task 5): mask personal data and remove links outside an allow-list."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}   # the platform's own domain (and its sub-domains)

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")                         # sixteen-digit card-like numbers
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?\d{5}[ -]?\d{5}(?!\d)")              # ten-digit mobile numbers
URL = re.compile(r"\bhttps?://[^\s)\]]+|\bwww\.[^\s)\]]+", flags=re.I)


def _allowed(url):
    host = urlparse(url if "://" in url else "http://" + url).hostname or ""
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def guard_output(text):
    """Order matters: links first (they can contain digits), then cards (16 digits) before phones (10 digits)."""
    text = URL.sub(lambda m: m.group(0) if _allowed(m.group(0)) else "[link removed]", text)
    text = EMAIL.sub("[EMAIL]", text)
    text = CARD.sub("[CARD]", text)
    text = PHONE.sub("[PHONE]", text)
    return text
