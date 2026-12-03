"""
src/url/feature_extractor.py
-----------------------------
URL lexical and structural feature extraction for phishing detection.

Design principles
-----------------
- All parsing is fully offline. No HTTP requests, no DNS lookups.
- Uses urllib.parse (stdlib) + tldextract (optional, for registered-domain).
- tldextract is configured with update=False to avoid network fetching of the
  Public Suffix List; it falls back to its bundled snapshot.
- Malformed and empty inputs are handled gracefully; an `is_malformed` flag
  is set rather than raising exceptions.
- No target label is used as input; features are computed purely from URL text.

Feature schema (all names stable across calls)
----------------------------------------------
See URL_FEATURE_SCHEMA dict at the bottom of this module.

Limitations
-----------
- tldextract uses a bundled PSL snapshot (not live). Newly registered TLDs
  may not be recognised. The `registered_domain_len` feature will be -1
  when tldextract is unavailable or parsing fails.
- IP-address hostnames are detected via a simple regex, not a full parser.
- Punycode/IDN detection checks for 'xn--' prefix in any hostname label.
- Suspicious token list is a documented heuristic, not a validated ground truth.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import urllib.parse
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency: tldextract
# ---------------------------------------------------------------------------
try:
    import tldextract as _tldextract
    # Disable live PSL network fetching; fall back to bundled snapshot.
    # tldextract >= 5.x replaced the `update` kwarg with `suffix_list_urls`.
    # Passing an empty tuple disables all network fetching.
    try:
        _TLDEXT = _tldextract.TLDExtract(suffix_list_urls=())
    except TypeError:
        # Fallback for older tldextract versions that accept `update`
        _TLDEXT = _tldextract.TLDExtract(update=False)  # type: ignore[call-arg]
    _TLDEXTRACT_AVAILABLE = True
except ImportError:
    _TLDEXT = None
    _TLDEXTRACT_AVAILABLE = False
    logger.warning(
        "tldextract not installed. registered_domain_len will be -1. "
        "Install with: pip install tldextract"
    )

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Default scheme applied to URLs that are missing one, for parsing purposes.
# The URL is still flagged as malformed (no_scheme=True).
_DEFAULT_SCHEME = "http"

# Regex for IPv4 addresses (strict dotted-decimal)
_IPV4_RE = re.compile(
    r"^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$"
)

# Regex to count percent-encoded sequences like %2F
_PERCENT_ENC_RE = re.compile(r"%[0-9A-Fa-f]{2}")

# Documented list of suspicious URL tokens (case-insensitive heuristics only).
# These are commonly observed in phishing URLs and academic literature.
# They are NOT proof of phishing. False positives and false negatives occur.
SUSPICIOUS_TOKENS: list[str] = [
    "login", "signin", "sign-in", "log-in", "logon",
    "verify", "verification", "validate", "validation",
    "account", "accounts",
    "secure", "security",
    "update", "confirm", "confirmation",
    "banking", "paypal", "apple", "google", "microsoft",
    "support", "helpdesk",
    "password", "passwd",
    "webscr", "cmd=",
]

# Missing-value sentinel for integer features that cannot be computed
MISSING_INT = -1

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_ipv4(hostname: str) -> bool:
    """Return True if hostname is a valid dotted-decimal IPv4 address."""
    m = _IPV4_RE.match(hostname)
    if not m:
        return False
    try:
        ipaddress.IPv4Address(hostname)
        return True
    except ValueError:
        return False


def _is_ipv6_literal(hostname: str) -> bool:
    """Return True if hostname is an IPv6 literal (brackets stripped)."""
    h = hostname.lstrip("[").rstrip("]")
    try:
        ipaddress.IPv6Address(h)
        return True
    except ValueError:
        return False


def _is_punycode(hostname: str) -> bool:
    """Return True if any label in the hostname uses ACE/Punycode encoding."""
    return any(label.lower().startswith("xn--") for label in hostname.split("."))


def _count_subdomains(parsed: urllib.parse.ParseResult, ext_result) -> int:
    """
    Count subdomain labels using tldextract if available; else fall back to
    counting dots in the hostname minus 1.

    Returns MISSING_INT if hostname is empty.
    """
    hostname = parsed.hostname or ""
    if not hostname:
        return MISSING_INT

    if _TLDEXTRACT_AVAILABLE and ext_result is not None:
        subdomain = ext_result.subdomain
        if subdomain:
            return len(subdomain.split("."))
        return 0  # no subdomain (e.g. "example.com")

    # Fallback: dots-based heuristic (inaccurate for ccTLDs like co.uk)
    dots = hostname.count(".")
    return max(0, dots - 1)


def _get_registered_domain(hostname: str, ext_result) -> str:
    """Return registered domain string, or '' if unavailable."""
    if _TLDEXTRACT_AVAILABLE and ext_result is not None:
        rd = ext_result.registered_domain
        return rd or ""
    return ""


def _safe_parse(url: str):
    """
    Attempt to parse a URL. Prepend a default scheme if missing.

    Returns (parsed, no_scheme, is_malformed).
    """
    if not url or not url.strip():
        return None, False, True

    url = url.strip()
    no_scheme = False

    # Detect missing scheme
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+\-.]*://", url):
        no_scheme = True
        url = f"{_DEFAULT_SCHEME}://{url}"

    try:
        parsed = urllib.parse.urlparse(url)
        # A completely empty netloc after scheme prepend means extremely malformed
        is_malformed = no_scheme and not parsed.netloc
        return parsed, no_scheme, is_malformed
    except Exception:
        return None, no_scheme, True


# ---------------------------------------------------------------------------
# Main extractor
# ---------------------------------------------------------------------------

def extract(url: Any) -> dict[str, Any]:
    """
    Extract URL features from a single URL string.

    Parameters
    ----------
    url : str or None
        The raw URL. Can be None, empty string, malformed, IPv4, IPv6,
        Unicode, punycode, etc.

    Returns
    -------
    dict mapping feature name → value (int, float, or bool).
    All keys are always present; missing values use MISSING_INT (-1) or False.

    Notes
    -----
    - Never makes network requests.
    - Is deterministic: same input always produces same output.
    - Does not use any label information.
    """
    # --- Handle None / non-string ---
    if url is None:
        return _missing_url_row()

    url_str = str(url).strip()
    if not url_str:
        return _missing_url_row()

    parsed, no_scheme, is_malformed = _safe_parse(url_str)

    if parsed is None:
        row = _missing_url_row()
        row["is_malformed"] = True
        return row

    hostname = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""
    fragment = parsed.fragment or ""
    netloc = parsed.netloc or ""

    # tldextract
    ext = None
    if _TLDEXTRACT_AVAILABLE:
        try:
            ext = _TLDEXT(hostname)
        except Exception:
            ext = None

    reg_domain = _get_registered_domain(hostname, ext)

    # --- Basic structure ---
    url_length = len(url_str)
    hostname_length = len(hostname)
    reg_domain_len = len(reg_domain) if reg_domain else MISSING_INT
    path_length = len(path)
    query_length = len(query)
    fragment_length = len(fragment)

    path_segments = [s for s in path.split("/") if s]
    n_path_segments = len(path_segments)
    n_query_params = len(urllib.parse.parse_qs(query)) if query else 0
    n_subdomains = _count_subdomains(parsed, ext)

    # --- Character patterns ---
    n_dots = url_str.count(".")
    n_hyphens = url_str.count("-")
    n_underscores = url_str.count("_")
    n_digits = sum(c.isdigit() for c in url_str)
    n_alpha = sum(c.isalpha() for c in url_str)
    n_special = sum(
        not (c.isalnum() or c in ".-_~:/?#[]@!$&'()*+,;=%") for c in url_str
    )
    n_at = url_str.count("@")
    n_percent_enc = len(_PERCENT_ENC_RE.findall(url_str))

    total_chars = n_digits + n_alpha
    digit_ratio = n_digits / total_chars if total_chars > 0 else 0.0

    # Suspiciously long tokens: path segments longer than 30 chars
    long_token_count = sum(1 for s in path_segments if len(s) > 30)

    # --- Host/scheme characteristics ---
    is_https = (parsed.scheme or "").lower() == "https"
    is_ip_host = _is_ipv4(hostname) or _is_ipv6_literal(hostname)
    is_punycode = _is_punycode(hostname) if hostname else False

    # Explicit non-default port
    try:
        port = parsed.port
    except ValueError:
        port = None
    default_ports = {"http": 80, "https": 443, "ftp": 21}
    has_non_default_port = (
        port is not None and port != default_ports.get((parsed.scheme or "").lower())
    )

    # Username / password in authority
    has_userinfo = bool(parsed.username or parsed.password)
    has_at_in_authority = "@" in netloc

    # IPv6 literal host
    has_ipv6_host = _is_ipv6_literal(hostname)

    # --- Suspicious token indicators ---
    url_lower = url_str.lower()
    suspicious_token_count = sum(
        1 for token in SUSPICIOUS_TOKENS if token in url_lower
    )

    return {
        # Basic structure
        "url_length":          url_length,
        "hostname_length":     hostname_length,
        "registered_domain_len": reg_domain_len,
        "path_length":         path_length,
        "query_length":        query_length,
        "fragment_length":     fragment_length,
        "n_path_segments":     n_path_segments,
        "n_query_params":      n_query_params,
        "n_subdomains":        n_subdomains,
        # Character patterns
        "n_dots":              n_dots,
        "n_hyphens":           n_hyphens,
        "n_underscores":       n_underscores,
        "n_digits":            n_digits,
        "n_alpha":             n_alpha,
        "n_special":           n_special,
        "digit_ratio":         round(digit_ratio, 6),
        "n_at":                n_at,
        "n_percent_enc":       n_percent_enc,
        "long_token_count":    long_token_count,
        # Host/scheme
        "is_https":            int(is_https),
        "is_ip_host":          int(is_ip_host),
        "is_punycode":         int(is_punycode),
        "has_non_default_port": int(has_non_default_port),
        "has_userinfo":        int(has_userinfo),
        "has_at_in_authority": int(has_at_in_authority),
        "has_ipv6_host":       int(has_ipv6_host),
        # Lexical heuristics
        "suspicious_token_count": suspicious_token_count,
        # Quality flags (NOT features for the model — metadata)
        "is_malformed":        int(is_malformed),
        "no_scheme":           int(no_scheme),
        "url_missing":         0,
    }


def _missing_url_row() -> dict[str, Any]:
    """Return a feature row with all values set to MISSING_INT / defaults."""
    return {
        "url_length":          MISSING_INT,
        "hostname_length":     MISSING_INT,
        "registered_domain_len": MISSING_INT,
        "path_length":         MISSING_INT,
        "query_length":        MISSING_INT,
        "fragment_length":     MISSING_INT,
        "n_path_segments":     MISSING_INT,
        "n_query_params":      MISSING_INT,
        "n_subdomains":        MISSING_INT,
        "n_dots":              MISSING_INT,
        "n_hyphens":           MISSING_INT,
        "n_underscores":       MISSING_INT,
        "n_digits":            MISSING_INT,
        "n_alpha":             MISSING_INT,
        "n_special":           MISSING_INT,
        "digit_ratio":         float("nan"),
        "n_at":                MISSING_INT,
        "n_percent_enc":       MISSING_INT,
        "long_token_count":    MISSING_INT,
        "is_https":            MISSING_INT,
        "is_ip_host":          MISSING_INT,
        "is_punycode":         MISSING_INT,
        "has_non_default_port": MISSING_INT,
        "has_userinfo":        MISSING_INT,
        "has_at_in_authority": MISSING_INT,
        "has_ipv6_host":       MISSING_INT,
        "suspicious_token_count": MISSING_INT,
        "is_malformed":        MISSING_INT,
        "no_scheme":           MISSING_INT,
        "url_missing":         1,
    }


def extract_batch(urls, sample_ids=None) -> "pd.DataFrame":
    """
    Extract features for an iterable of URLs.

    Parameters
    ----------
    urls       : iterable of str or None
    sample_ids : iterable of IDs aligned with urls, or None

    Returns
    -------
    pd.DataFrame with one row per URL and a 'sample_id' column if provided.

    Notes
    -----
    Labels, split assignments, and file paths must NOT be passed into this
    function. Callers are responsible for keeping those columns separate.
    """
    import pandas as pd

    rows = []
    for url in urls:
        rows.append(extract(url))

    df = pd.DataFrame(rows)
    if sample_ids is not None:
        df.insert(0, "sample_id", list(sample_ids))
    return df


# ---------------------------------------------------------------------------
# Feature schema documentation
# ---------------------------------------------------------------------------

URL_FEATURE_SCHEMA: dict[str, dict] = {
    "url_length":             {"type": "int",   "missing": MISSING_INT, "desc": "Total URL character length"},
    "hostname_length":        {"type": "int",   "missing": MISSING_INT, "desc": "Hostname character length"},
    "registered_domain_len":  {"type": "int",   "missing": MISSING_INT, "desc": "Registered domain length (tldextract); -1 if unavailable"},
    "path_length":            {"type": "int",   "missing": MISSING_INT, "desc": "Path component character length"},
    "query_length":           {"type": "int",   "missing": MISSING_INT, "desc": "Query string character length"},
    "fragment_length":        {"type": "int",   "missing": MISSING_INT, "desc": "Fragment character length"},
    "n_path_segments":        {"type": "int",   "missing": MISSING_INT, "desc": "Number of non-empty path segments"},
    "n_query_params":         {"type": "int",   "missing": MISSING_INT, "desc": "Number of distinct query parameter keys"},
    "n_subdomains":           {"type": "int",   "missing": MISSING_INT, "desc": "Number of subdomain labels (tldextract-aware)"},
    "n_dots":                 {"type": "int",   "missing": MISSING_INT, "desc": "Total dot count in full URL"},
    "n_hyphens":              {"type": "int",   "missing": MISSING_INT, "desc": "Total hyphen count in full URL"},
    "n_underscores":          {"type": "int",   "missing": MISSING_INT, "desc": "Total underscore count in full URL"},
    "n_digits":               {"type": "int",   "missing": MISSING_INT, "desc": "Total digit count in full URL"},
    "n_alpha":                {"type": "int",   "missing": MISSING_INT, "desc": "Total alphabetic character count in full URL"},
    "n_special":              {"type": "int",   "missing": MISSING_INT, "desc": "Special character count (not alphanumeric or common URL chars)"},
    "digit_ratio":            {"type": "float", "missing": float("nan"), "desc": "Digit count / (digit + alpha count); NaN if both zero"},
    "n_at":                   {"type": "int",   "missing": MISSING_INT, "desc": "Count of '@' characters in full URL"},
    "n_percent_enc":          {"type": "int",   "missing": MISSING_INT, "desc": "Count of percent-encoded sequences (%XX)"},
    "long_token_count":       {"type": "int",   "missing": MISSING_INT, "desc": "Path segments with length > 30 chars"},
    "is_https":               {"type": "int",   "missing": MISSING_INT, "desc": "1 if scheme is https, 0 otherwise"},
    "is_ip_host":             {"type": "int",   "missing": MISSING_INT, "desc": "1 if hostname is an IP address (IPv4 or IPv6)"},
    "is_punycode":            {"type": "int",   "missing": MISSING_INT, "desc": "1 if hostname contains any xn-- ACE label"},
    "has_non_default_port":   {"type": "int",   "missing": MISSING_INT, "desc": "1 if explicit non-standard port is present"},
    "has_userinfo":           {"type": "int",   "missing": MISSING_INT, "desc": "1 if username or password is present in URL authority"},
    "has_at_in_authority":    {"type": "int",   "missing": MISSING_INT, "desc": "1 if '@' appears in the netloc component"},
    "has_ipv6_host":          {"type": "int",   "missing": MISSING_INT, "desc": "1 if hostname is an IPv6 literal"},
    "suspicious_token_count": {"type": "int",   "missing": MISSING_INT, "desc": "Count of documented suspicious tokens (heuristic, not ground truth)"},
    "is_malformed":           {"type": "int",   "missing": MISSING_INT, "desc": "Metadata: 1 if URL was malformed/unparseable"},
    "no_scheme":              {"type": "int",   "missing": MISSING_INT, "desc": "Metadata: 1 if URL had no scheme and was prepended with http://"},
    "url_missing":            {"type": "int",   "missing": 1,           "desc": "Metadata: 1 if URL input was None or empty"},
}
