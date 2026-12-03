"""
src/html/feature_extractor.py
------------------------------
HTML/DOM and visible-text feature extraction for phishing detection.

Design principles
-----------------
- Parses HTML locally using BeautifulSoup (lxml or html.parser fallback).
- Never executes JavaScript. Never fetches external resources.
- Treats all HTML as untrusted input.
- Configurable maximum input size to avoid memory exhaustion.
- Missing HTML is represented explicitly and is distinct from empty HTML.
- No label information is used; features are computed purely from markup.

Limitations / documentation
----------------------------
- BeautifulSoup does NOT reproduce browser rendering or JavaScript execution.
  Dynamically generated content, CSS-hidden elements, or JS-inserted DOM nodes
  are not visible to this extractor.
- Cross-host comparison is a string comparison of parsed hostnames; it does
  not resolve CNAME chains or validate TLS certificates.
- Visibility detection relies on documented HTML attributes (hidden, type=hidden,
  display:none). CSS classes and computed styles are not evaluated.
- An individual feature does not prove phishing. These are statistical inputs
  to a downstream classifier.

Feature schema
--------------
See HTML_FEATURE_SCHEMA at the bottom of this module.
"""

from __future__ import annotations

import logging
import re
import urllib.parse
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependency: BeautifulSoup
# ---------------------------------------------------------------------------
try:
    from bs4 import BeautifulSoup, FeatureNotFound
    _BS4_AVAILABLE = True
except ImportError:
    _BS4_AVAILABLE = False
    logger.error(
        "beautifulsoup4 not installed. HTML feature extraction will not work. "
        "Install with: pip install beautifulsoup4 lxml"
    )

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Maximum HTML input size in bytes (10 MB). Larger inputs are truncated.
DEFAULT_MAX_HTML_BYTES: int = 10 * 1024 * 1024  # 10 MB

# Attributes that indicate a hidden element
_HIDDEN_ATTRS = {"hidden"}

# Inline style patterns for display:none and visibility:hidden
_HIDDEN_STYLE_RE = re.compile(
    r"(display\s*:\s*none|visibility\s*:\s*hidden)", re.IGNORECASE
)

# Event-handler attribute prefix
_EVENT_ATTR_RE = re.compile(r"^on[a-z]+$", re.IGNORECASE)

# Password-related field names / autocomplete values
_PASSWORD_FIELD_NAMES = {"password", "passwd", "pass", "pwd", "new-password", "current-password"}

MISSING_INT = -1

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_visible_text(soup) -> str:
    """Extract all visible text nodes without mutating the soup."""
    ignored = {"script", "style", "head", "meta", "noscript"}
    texts = []
    for s in soup.find_all(string=True):
        if any(getattr(p, "name", None) in ignored for p in s.parents):
            continue
        text = s.strip()
        if text:
            texts.append(text)
    return " ".join(texts)



def _is_hidden_element(tag) -> bool:
    """Return True if the element has documented hidden attributes or inline style."""
    if tag.has_attr("hidden"):
        return True
    if tag.get("type", "").lower() == "hidden":
        return True
    style = tag.get("style", "")
    if style and _HIDDEN_STYLE_RE.search(style):
        return True
    return False


def _has_event_handler(tag) -> bool:
    """Return True if the element has any on* event-handler attribute."""
    return any(_EVENT_ATTR_RE.match(attr) for attr in tag.attrs)


def _hostname(url_str: str) -> str:
    """Parse and return the hostname of a URL string. Returns '' on failure."""
    if not url_str:
        return ""
    # Add scheme if missing for parsing
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+\-.]*://", url_str):
        url_str = "http://" + url_str.lstrip("/")
    try:
        return urllib.parse.urlparse(url_str).hostname or ""
    except Exception:
        return ""


def _is_external(href: str, base_host: str) -> bool:
    """
    Return True if href points to a different hostname than base_host.
    Comparison is offline string comparison only.
    """
    if not href or not base_host:
        return False
    if href.startswith(("//", "http://", "https://")):
        return _hostname(href) not in ("", base_host)
    return False


def _is_password_field(tag) -> bool:
    """Return True if input tag is a password-type or has a password-related name."""
    if tag.get("type", "").lower() == "password":
        return True
    name = tag.get("name", "").lower()
    autocomplete = tag.get("autocomplete", "").lower()
    return name in _PASSWORD_FIELD_NAMES or autocomplete in _PASSWORD_FIELD_NAMES


# ---------------------------------------------------------------------------
# Main extractor
# ---------------------------------------------------------------------------

def extract(
    html: Optional[str],
    base_url: Optional[str] = None,
    max_bytes: int = DEFAULT_MAX_HTML_BYTES,
) -> dict[str, Any]:
    """
    Extract HTML/DOM features from an HTML string.

    Parameters
    ----------
    html     : Raw HTML text, or None if HTML is not available.
    base_url : Optional URL of the page, used for cross-host comparisons
               (offline string comparison only — no network access).
    max_bytes: Maximum input size in bytes. Larger inputs are truncated before
               parsing to prevent memory exhaustion.

    Returns
    -------
    dict mapping feature name → value. All keys always present.
    Missing inputs set html_missing=1. Empty valid inputs parse normally.

    Notes
    -----
    - JavaScript is NEVER executed.
    - External resources are NEVER fetched.
    - This function is deterministic.
    """
    if html is None or (isinstance(html, str) and not html.strip()):
        return _missing_html_row()

    if not _BS4_AVAILABLE:
        row = _missing_html_row()
        row["html_missing"] = 0
        row["parse_success"] = 0
        return row

    # Enforce size limit
    html_str = str(html)
    html_bytes = html_str.encode("utf-8", errors="replace")
    if len(html_bytes) > max_bytes:
        html_str = html_bytes[:max_bytes].decode("utf-8", errors="replace")
        logger.warning("HTML input truncated to %d bytes", max_bytes)

    html_length = len(html_str)

    # Parse
    try:
        soup = BeautifulSoup(html_str, "lxml")
        parse_success = 1
    except Exception:
        try:
            soup = BeautifulSoup(html_str, "html.parser")
            parse_success = 1
        except Exception:
            return _parse_failed_row(html_length)

    base_host = _hostname(base_url) if base_url else ""

    # --- Visible text ---
    try:
        visible_text = _get_visible_text(soup)
    except Exception:
        visible_text = ""

    visible_text_length = len(visible_text)
    n_text_tokens = len(visible_text.split()) if visible_text.strip() else 0

    # --- Title ---
    title_tag = soup.find("title")
    title_text = title_tag.get_text(strip=True) if title_tag else ""
    title_length = len(title_text)
    has_empty_title = int(not title_text)

    # --- DOM counts ---
    all_tags = soup.find_all(True)

    forms       = soup.find_all("form")
    inputs      = soup.find_all("input")
    scripts     = soup.find_all("script")
    iframes     = soup.find_all("iframe")
    anchors     = soup.find_all("a")
    images      = soup.find_all("img")
    buttons     = soup.find_all("button")

    n_forms    = len(forms)
    n_inputs   = len(inputs)
    n_scripts  = len(scripts)
    n_iframes  = len(iframes)
    n_anchors  = len(anchors)
    n_images   = len(images)
    n_buttons  = len(buttons)

    # Password inputs
    password_inputs = [t for t in inputs if _is_password_field(t)]
    n_password_inputs = len(password_inputs)

    # Submit buttons
    submit_buttons = [
        t for t in inputs if t.get("type", "").lower() == "submit"
    ] + [
        t for t in buttons if t.get("type", "").lower() in ("submit", "")
    ]
    n_submit_buttons = len(submit_buttons)

    # Hidden elements
    n_hidden = sum(1 for t in all_tags if _is_hidden_element(t))

    # Event-handler elements
    n_event_handlers = sum(1 for t in all_tags if _has_event_handler(t))

    # Password-related non-type fields
    n_password_name_fields = sum(
        1 for t in inputs
        if t.get("name", "").lower() in _PASSWORD_FIELD_NAMES
        or t.get("autocomplete", "").lower() in _PASSWORD_FIELD_NAMES
    )

    # External-looking resources (img src, script src, link href, iframe src)
    n_external_resources = 0
    if base_host:
        for tag in soup.find_all(["img", "script", "link", "iframe"]):
            src = tag.get("src") or tag.get("href") or ""
            if _is_external(src, base_host):
                n_external_resources += 1

    # --- Form analysis ---
    n_forms_missing_action = sum(1 for f in forms if not f.get("action", "").strip())
    n_forms_external_action = 0
    if base_host:
        for f in forms:
            action = f.get("action", "").strip()
            if action and _is_external(action, base_host):
                n_forms_external_action += 1

    n_forms_with_password = sum(
        1 for f in forms if f.find("input", {"type": "password"})
    )

    # --- Anchor analysis ---
    n_anchors_missing_href = sum(
        1 for a in anchors if not a.get("href", "").strip()
    )
    n_anchors_empty_text = sum(
        1 for a in anchors if not a.get_text(strip=True)
    )

    return {
        # Document properties
        "html_length":           html_length,
        "visible_text_length":   visible_text_length,
        "title_length":          title_length,
        "n_text_tokens":         n_text_tokens,
        "has_empty_title":       has_empty_title,
        "parse_success":         parse_success,
        "html_missing":          0,
        # DOM structure
        "n_forms":               n_forms,
        "n_inputs":              n_inputs,
        "n_password_inputs":     n_password_inputs,
        "n_submit_buttons":      n_submit_buttons,
        "n_buttons":             n_buttons,
        "n_anchors":             n_anchors,
        "n_scripts":             n_scripts,
        "n_iframes":             n_iframes,
        "n_images":              n_images,
        "n_external_resources":  n_external_resources,
        "n_hidden":              n_hidden,
        "n_event_handlers":      n_event_handlers,
        "n_password_name_fields": n_password_name_fields,
        # Form/URL relationships
        "n_forms_missing_action":    n_forms_missing_action,
        "n_forms_external_action":   n_forms_external_action,
        "n_anchors_missing_href":    n_anchors_missing_href,
        "n_anchors_empty_text":      n_anchors_empty_text,
        "n_forms_with_password":     n_forms_with_password,
    }


def _missing_html_row() -> dict[str, Any]:
    """Row for when HTML is None (not available)."""
    return {k: MISSING_INT for k in HTML_FEATURE_SCHEMA} | {
        "html_missing": 1,
        "parse_success": 0,
    }


def _parse_failed_row(html_length: int) -> dict[str, Any]:
    """Row for when HTML is present but parsing completely failed."""
    row = _missing_html_row()
    row["html_missing"] = 0
    row["html_length"] = html_length
    return row


def extract_batch(html_list, sample_ids=None, base_urls=None, max_bytes: int = DEFAULT_MAX_HTML_BYTES):
    """
    Extract HTML features for an iterable of HTML strings.

    Parameters
    ----------
    html_list  : iterable of str or None
    sample_ids : iterable of IDs aligned with html_list, or None
    base_urls  : iterable of base URLs aligned with html_list, or None
    max_bytes  : maximum HTML size per document

    Returns
    -------
    pd.DataFrame

    Notes
    -----
    Documents are processed one at a time to limit peak memory usage.
    """
    import pandas as pd

    base_urls_iter = base_urls if base_urls is not None else [None] * len(list(html_list))
    rows = []
    for html, burl in zip(html_list, base_urls_iter):
        rows.append(extract(html, base_url=burl, max_bytes=max_bytes))

    df = pd.DataFrame(rows)
    if sample_ids is not None:
        df.insert(0, "sample_id", list(sample_ids))
    return df


# ---------------------------------------------------------------------------
# Feature schema documentation
# ---------------------------------------------------------------------------

HTML_FEATURE_SCHEMA: dict[str, dict] = {
    "html_length":           {"type": "int", "missing": MISSING_INT, "desc": "HTML string byte length"},
    "visible_text_length":   {"type": "int", "missing": MISSING_INT, "desc": "Visible text character count (after stripping scripts/styles)"},
    "title_length":          {"type": "int", "missing": MISSING_INT, "desc": "<title> tag text length"},
    "n_text_tokens":         {"type": "int", "missing": MISSING_INT, "desc": "Non-empty whitespace-split text tokens"},
    "has_empty_title":       {"type": "int", "missing": MISSING_INT, "desc": "1 if <title> is missing or empty"},
    "parse_success":         {"type": "int", "missing": 0,           "desc": "1 if BeautifulSoup parsed without fatal error"},
    "html_missing":          {"type": "int", "missing": 1,           "desc": "1 if HTML input was None (not available)"},
    "n_forms":               {"type": "int", "missing": MISSING_INT, "desc": "Number of <form> elements"},
    "n_inputs":              {"type": "int", "missing": MISSING_INT, "desc": "Number of <input> elements"},
    "n_password_inputs":     {"type": "int", "missing": MISSING_INT, "desc": "Number of password-type inputs"},
    "n_submit_buttons":      {"type": "int", "missing": MISSING_INT, "desc": "Number of submit inputs and buttons"},
    "n_buttons":             {"type": "int", "missing": MISSING_INT, "desc": "Number of <button> elements"},
    "n_anchors":             {"type": "int", "missing": MISSING_INT, "desc": "Number of <a> elements"},
    "n_scripts":             {"type": "int", "missing": MISSING_INT, "desc": "Number of <script> elements"},
    "n_iframes":             {"type": "int", "missing": MISSING_INT, "desc": "Number of <iframe> elements"},
    "n_images":              {"type": "int", "missing": MISSING_INT, "desc": "Number of <img> elements"},
    "n_external_resources":  {"type": "int", "missing": MISSING_INT, "desc": "External-looking resource refs (string comparison; requires base_url)"},
    "n_hidden":              {"type": "int", "missing": MISSING_INT, "desc": "Elements with hidden attribute, type=hidden, or display:none/visibility:hidden style"},
    "n_event_handlers":      {"type": "int", "missing": MISSING_INT, "desc": "Elements with any on* event-handler attribute"},
    "n_password_name_fields": {"type": "int", "missing": MISSING_INT, "desc": "Inputs with password-related name or autocomplete attributes"},
    "n_forms_missing_action":   {"type": "int", "missing": MISSING_INT, "desc": "Forms with missing or empty action attribute"},
    "n_forms_external_action":  {"type": "int", "missing": MISSING_INT, "desc": "Forms with action pointing to a different hostname (requires base_url)"},
    "n_anchors_missing_href":   {"type": "int", "missing": MISSING_INT, "desc": "Anchor elements with missing or empty href"},
    "n_anchors_empty_text":     {"type": "int", "missing": MISSING_INT, "desc": "Anchor elements with no visible text"},
    "n_forms_with_password":    {"type": "int", "missing": MISSING_INT, "desc": "Forms that contain at least one password input"},
}
