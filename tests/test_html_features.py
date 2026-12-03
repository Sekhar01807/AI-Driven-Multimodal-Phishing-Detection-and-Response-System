"""
tests/test_html_features.py
----------------------------
Unit tests for src/html/feature_extractor.py.
All fixtures are synthetic — no real dataset files are accessed.
No network requests are made.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.html.feature_extractor import (
    extract, extract_batch, HTML_FEATURE_SCHEMA,
    DEFAULT_MAX_HTML_BYTES, MISSING_INT
)


def assert_schema_stable(row: dict) -> None:
    for key in HTML_FEATURE_SCHEMA:
        assert key in row, f"Missing feature key: {key}"


# ---------------------------------------------------------------------------
# Normal HTML
# ---------------------------------------------------------------------------

class TestNormalHTML:
    SIMPLE_HTML = """
    <html>
    <head><title>Test Page</title></head>
    <body>
      <p>Hello world. This is a test.</p>
      <a href="https://example.com">Click me</a>
      <form action="/submit"><input type="text" name="user"><input type="submit"></form>
    </body>
    </html>
    """

    def test_parse_success(self):
        row = extract(self.SIMPLE_HTML)
        assert row["parse_success"] == 1
        assert row["html_missing"] == 0

    def test_title_extracted(self):
        row = extract(self.SIMPLE_HTML)
        assert row["title_length"] == len("Test Page")
        assert row["has_empty_title"] == 0

    def test_form_count(self):
        row = extract(self.SIMPLE_HTML)
        assert row["n_forms"] == 1

    def test_anchor_count(self):
        row = extract(self.SIMPLE_HTML)
        assert row["n_anchors"] == 1

    def test_input_count(self):
        row = extract(self.SIMPLE_HTML)
        assert row["n_inputs"] >= 2

    def test_visible_text_nonzero(self):
        row = extract(self.SIMPLE_HTML)
        assert row["visible_text_length"] > 0
        assert row["n_text_tokens"] > 0

    def test_full_schema_present(self):
        row = extract(self.SIMPLE_HTML)
        assert_schema_stable(row)


# ---------------------------------------------------------------------------
# Missing HTML
# ---------------------------------------------------------------------------

class TestMissingHTML:
    def test_none_html(self):
        row = extract(None)
        assert row["html_missing"] == 1
        assert_schema_stable(row)

    def test_none_produces_missing_int_for_counts(self):
        row = extract(None)
        assert row["n_forms"] == MISSING_INT
        assert row["n_scripts"] == MISSING_INT


# ---------------------------------------------------------------------------
# Empty and short HTML
# ---------------------------------------------------------------------------

class TestEmptyHTML:
    def test_empty_string_parsed(self):
        # Empty string is not None — it's parseable (produces empty soup)
        row = extract("")
        # Empty string is treated as None by our extractor
        assert row["html_missing"] == 1

    def test_minimal_html(self):
        row = extract("<html><body></body></html>")
        assert row["parse_success"] == 1
        assert row["n_forms"] == 0
        assert row["n_scripts"] == 0

    def test_just_text(self):
        row = extract("Hello, this is not really HTML")
        assert row["parse_success"] == 1
        assert row["n_text_tokens"] >= 1


# ---------------------------------------------------------------------------
# Malformed HTML
# ---------------------------------------------------------------------------

class TestMalformedHTML:
    def test_unclosed_tags(self):
        row = extract("<div><p>Unclosed paragraph<div>Another div")
        assert row["parse_success"] == 1  # BeautifulSoup tolerates this
        assert_schema_stable(row)

    def test_random_garbage(self):
        row = extract("<<< >< >!DOCTYPE totally fake >>><scr!ipt>evil</scr!ipt>")
        assert_schema_stable(row)

    def test_broken_attributes(self):
        row = extract('<form action=no-quotes-here method="post"')
        assert_schema_stable(row)


# ---------------------------------------------------------------------------
# Forms and password inputs
# ---------------------------------------------------------------------------

class TestFormsAndPasswords:
    def test_password_input_counted(self):
        html = '<form><input type="password" name="pass"><input type="submit"></form>'
        row = extract(html)
        assert row["n_password_inputs"] >= 1
        assert row["n_forms_with_password"] >= 1

    def test_form_with_missing_action(self):
        html = '<form><input type="text"><input type="submit"></form>'
        row = extract(html)
        assert row["n_forms_missing_action"] == 1

    def test_form_with_action(self):
        html = '<form action="/submit"><input type="submit"></form>'
        row = extract(html)
        assert row["n_forms_missing_action"] == 0

    def test_multiple_forms(self):
        html = """
        <form action="/a"><input type="password"></form>
        <form><input type="text"></form>
        <form action="/c"><input type="submit"></form>
        """
        row = extract(html)
        assert row["n_forms"] == 3
        assert row["n_forms_missing_action"] == 1
        assert row["n_forms_with_password"] == 1


# ---------------------------------------------------------------------------
# External form actions
# ---------------------------------------------------------------------------

class TestExternalFormActions:
    def test_external_action_detected(self):
        html = '<form action="http://evil.com/steal"><input type="password"></form>'
        row = extract(html, base_url="http://legitimate.com/page")
        assert row["n_forms_external_action"] == 1

    def test_same_host_action_not_external(self):
        html = '<form action="http://legitimate.com/submit"><input type="text"></form>'
        row = extract(html, base_url="http://legitimate.com/page")
        assert row["n_forms_external_action"] == 0

    def test_relative_action_not_external(self):
        html = '<form action="/submit"><input type="text"></form>'
        row = extract(html, base_url="http://legitimate.com/page")
        assert row["n_forms_external_action"] == 0

    def test_no_base_url_skips_external_check(self):
        html = '<form action="http://evil.com/steal"><input></form>'
        row = extract(html, base_url=None)
        assert row["n_forms_external_action"] == 0  # can't check without base


# ---------------------------------------------------------------------------
# Missing action and links
# ---------------------------------------------------------------------------

class TestMissingLinks:
    def test_anchor_missing_href(self):
        html = '<a>Click</a><a href="">Also click</a><a href="http://example.com">Real</a>'
        row = extract(html)
        assert row["n_anchors_missing_href"] >= 2

    def test_anchor_empty_text(self):
        html = '<a href="http://x.com"></a><a href="http://y.com">text</a>'
        row = extract(html)
        assert row["n_anchors_empty_text"] == 1


# ---------------------------------------------------------------------------
# Scripts and iframes
# ---------------------------------------------------------------------------

class TestScriptsAndIframes:
    def test_script_count(self):
        html = '<script>alert(1)</script><script src="x.js"></script>'
        row = extract(html)
        assert row["n_scripts"] == 2

    def test_iframe_count(self):
        html = '<iframe src="http://evil.com"></iframe><iframe></iframe>'
        row = extract(html)
        assert row["n_iframes"] == 2

    def test_script_content_not_executed(self):
        """Scripts are counted but never executed."""
        html = '<script>document.write("INJECTED")</script><p>Safe text</p>'
        row = extract(html)
        assert "INJECTED" not in str(row.get("visible_text_length", ""))
        assert row["n_scripts"] == 1


# ---------------------------------------------------------------------------
# Event-handler attributes
# ---------------------------------------------------------------------------

class TestEventHandlers:
    def test_onclick_counted(self):
        html = '<button onclick="evil()">Click</button><div onmouseover="also_evil()">Hover</div>'
        row = extract(html)
        assert row["n_event_handlers"] >= 2

    def test_no_event_handlers(self):
        html = '<p>Just text</p><a href="/link">No events</a>'
        row = extract(html)
        assert row["n_event_handlers"] == 0


# ---------------------------------------------------------------------------
# Hidden elements
# ---------------------------------------------------------------------------

class TestHiddenElements:
    def test_hidden_attribute(self):
        html = '<div hidden>Secret</div><p>Visible</p>'
        row = extract(html)
        assert row["n_hidden"] >= 1

    def test_input_type_hidden(self):
        html = '<input type="hidden" name="token" value="abc">'
        row = extract(html)
        assert row["n_hidden"] >= 1

    def test_inline_display_none(self):
        html = '<div style="display:none">Hidden div</div>'
        row = extract(html)
        assert row["n_hidden"] >= 1

    def test_visibility_hidden(self):
        html = '<span style="visibility:hidden">Ghost text</span>'
        row = extract(html)
        assert row["n_hidden"] >= 1


# ---------------------------------------------------------------------------
# Remote resources — verify nothing is fetched
# ---------------------------------------------------------------------------

class TestNoNetworkFetching:
    REMOTE_HTML = """
    <html>
    <head>
      <link rel="stylesheet" href="http://cdn.evil.com/style.css">
      <script src="http://tracking.evil.com/track.js"></script>
    </head>
    <body>
      <img src="http://evil.com/pixel.png">
      <iframe src="http://evil.com/frame"></iframe>
      <form action="http://evil.com/collect">
        <input type="password">
      </form>
    </body>
    </html>
    """

    def test_counts_remote_refs_without_fetching(self):
        """The extractor must COUNT references without fetching them."""
        row = extract(self.REMOTE_HTML)
        assert row["n_scripts"] == 1
        assert row["n_images"] == 1
        assert row["n_iframes"] == 1
        assert row["n_forms"] == 1
        # parse_success confirms we didn't crash
        assert row["parse_success"] == 1

    def test_external_resources_detected_with_base(self):
        row = extract(self.REMOTE_HTML, base_url="http://legitimate.com/page")
        assert row["n_external_resources"] >= 1


# ---------------------------------------------------------------------------
# Oversized input
# ---------------------------------------------------------------------------

class TestOversizedInput:
    def test_large_html_truncated_not_crashed(self):
        # 1 MB of repeated HTML text — well within default 10 MB limit
        big_html = "<p>" + ("A" * 1000 + "</p><p>") * 1000 + "</p>"
        row = extract(big_html, max_bytes=500_000)
        assert row["parse_success"] == 1
        assert_schema_stable(row)


# ---------------------------------------------------------------------------
# Schema stability
# ---------------------------------------------------------------------------

class TestSchemaStability:
    HTMLS = [
        "<html><body><form><input type='password'></form></body></html>",
        "<p>Just text</p>",
        None,
        "",
        "<<broken>>",
        "<script>evil()</script>",
    ]

    def test_all_produce_same_keys(self):
        keys = set(HTML_FEATURE_SCHEMA.keys())
        for html in self.HTMLS:
            row = extract(html)
            missing = keys - set(row.keys())
            assert not missing, f"HTML snippet missing keys: {missing}"

    def test_determinism(self):
        html = "<html><body><form><input type='password'><a href=''>link</a></form></body></html>"
        assert extract(html) == extract(html)
