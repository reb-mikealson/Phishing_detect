import math
import re
from urllib.parse import urlparse
import pandas as pd

SUSPICIOUS_KEYWORDS = (
    "login", "verify", "update", "secure", "account", "signin",
    "confirm", "banking", "wallet", "suspend", "free", "bonus",
)
IP_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")

FEATURE_COLUMNS = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "count_dots",
    "count_hyphens",
    "count_underscores",
    "count_slashes",
    "count_question",
    "count_equal",
    "count_at",
    "count_percent",
    "count_digits",
    "digit_ratio",
    "num_subdomains",
    "has_ip_address",
    "suspicious_keyword_count",
    "hostname_entropy",
    "path_entropy",
]


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in freq.values())


def _normalize_url(url: str) -> str:
    url = str(url).strip()
    if not url:
        return "http://"
    if "://" not in url:
        return f"http://{url}"
    return url


def extract_url_features(url: str) -> dict[str, float]:
    normalized = _normalize_url(url)
    parsed = urlparse(normalized)

    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""

    url_len = len(url)
    host_len = len(host)
    path_len = len(path)
    query_len = len(query)

    digits = sum(ch.isdigit() for ch in url)
    lower_url = url.lower()

    host_parts = [p for p in host.split(".") if p]
    num_subdomains = max(len(host_parts) - 2, 0) if len(host_parts) >= 2 else 0

    return {
        "url_length": float(url_len),
        "hostname_length": float(host_len),
        "path_length": float(path_len),
        "query_length": float(query_len),
        "count_dots": float(url.count(".")),
        "count_hyphens": float(url.count("-")),
        "count_underscores": float(url.count("_")),
        "count_slashes": float(url.count("/")),
        "count_question": float(url.count("?")),
        "count_equal": float(url.count("=")),
        "count_at": float(url.count("@")),
        "count_percent": float(url.count("%")),
        "count_digits": float(digits),
        "digit_ratio": float(digits / url_len) if url_len else 0.0,
        "num_subdomains": float(num_subdomains),
        "has_ip_address": float(bool(IP_RE.match(host))),
        "suspicious_keyword_count": float(
            sum(kw in lower_url for kw in SUSPICIOUS_KEYWORDS)
        ),
        "hostname_entropy": float(_shannon_entropy(host)),
        "path_entropy": float(_shannon_entropy(path)),
    }


def extract_features_df(urls) -> pd.DataFrame:
    rows = [extract_url_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)