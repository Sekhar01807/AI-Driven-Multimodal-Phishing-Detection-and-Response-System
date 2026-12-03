"""
tests/test_url_features.py
--------------------------
Unit tests for src/url/feature_extractor.py.
All fixtures are synthetic — no real dataset files are accessed.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.url.feature_extractor import extract, extract_batch, URL_FEATURE_SCHEMA, MISSING_INT


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def assert_schema_stable(row: dict) -> None:
    """Verify all schema keys are present in the output row."""
    for key in URL_FEATURE_SCHEMA:
        assert key in row, f"Missing feature key: {key}"


# ---------------------------------------------------------------------------
# Standard URLs
# ---------------------------------------------------------------------------

class TestStandardUrls:
    def test_https_url(self):
        row = extract("https://www.example.com/path?q=1#frag")
        assert row["is_https"] == 1
        assert row["url_missing"] == 0
        assert row["hostname_length"] > 0
        assert row["n_query_params"] == 1
        assert row["fragment_length"] > 0

    def test_http_url(self):
        row = extract("http://phishing-site.com/login")
        assert row["is_https"] == 0
        assert row["n_hyphens"] >= 1

    def test_full_schema_present_https(self):
        row = extract("https://example.com")
        assert_schema_stable(row)

    def test_url_length(self):
        url = "https://example.com/abc"
        row = extract(url)
        assert row["url_length"] == len(url)

    def test_path_segments(self):
        row = extract("https://example.com/a/b/c")
        assert row["n_path_segments"] == 3

    def test_query_params(self):
        row = extract("https://example.com/?foo=1&bar=2&baz=3")
        assert row["n_query_params"] == 3

    def test_digits_count(self):
        row = extract("https://123.example.com/path456")
        assert row["n_digits"] >= 6


# ---------------------------------------------------------------------------
# Missing scheme
# ---------------------------------------------------------------------------

class TestMissingScheme:
    def test_no_scheme_flagged(self):
        row = extract("www.example.com/login")
        assert row["no_scheme"] == 1
        assert row["url_missing"] == 0

    def test_no_scheme_still_extracts_hostname(self):
        row = extract("example.com")
        assert row["hostname_length"] > 0


# ---------------------------------------------------------------------------
# Empty and None
# ---------------------------------------------------------------------------

class TestEmptyAndNone:
    def test_none_url(self):
        row = extract(None)
        assert row["url_missing"] == 1
        assert_schema_stable(row)

    def test_empty_string(self):
        row = extract("")
        assert row["url_missing"] == 1
        assert_schema_stable(row)

    def test_whitespace_only(self):
        row = extract("   ")
        assert row["url_missing"] == 1


# ---------------------------------------------------------------------------
# Malformed URLs
# ---------------------------------------------------------------------------

class TestMalformed:
    def test_gibberish(self):
        row = extract("not_a_url_at_all!!!")
        assert_schema_stable(row)

    def test_bare_at_sign(self):
        row = extract("@@@")
        assert_schema_stable(row)

    def test_very_long_url(self):
        url = "https://example.com/" + "a" * 2000
        row = extract(url)
        assert row["url_length"] > 2000

    def test_unicode_url(self):
        row = extract("https://münchen.de/über/uns")
        assert_schema_stable(row)
        assert row["url_missing"] == 0


# ---------------------------------------------------------------------------
# IPv4 and IPv6
# ---------------------------------------------------------------------------

class TestIPAddresses:
    def test_ipv4_host(self):
        row = extract("http://192.168.1.1/admin")
        assert row["is_ip_host"] == 1

    def test_ipv4_public(self):
        row = extract("http://8.8.8.8/dns")
        assert row["is_ip_host"] == 1

    def test_ipv6_literal(self):
        row = extract("http://[2001:db8::1]/page")
        assert row["is_ip_host"] == 1
        assert row["has_ipv6_host"] == 1

    def test_regular_hostname_not_ip(self):
        row = extract("https://example.com")
        assert row["is_ip_host"] == 0


# ---------------------------------------------------------------------------
# Punycode / IDN
# ---------------------------------------------------------------------------

class TestPunycode:
    def test_punycode_hostname(self):
        row = extract("https://xn--bcher-kva.example.com")
        assert row["is_punycode"] == 1

    def test_normal_hostname_not_punycode(self):
        row = extract("https://www.example.com")
        assert row["is_punycode"] == 0


# ---------------------------------------------------------------------------
# Explicit ports
# ---------------------------------------------------------------------------

class TestPorts:
    def test_non_default_port_http(self):
        row = extract("http://example.com:8080/page")
        assert row["has_non_default_port"] == 1

    def test_default_port_https(self):
        row = extract("https://example.com:443/page")
        assert row["has_non_default_port"] == 0

    def test_non_default_port_https(self):
        row = extract("https://example.com:8443/page")
        assert row["has_non_default_port"] == 1


# ---------------------------------------------------------------------------
# Username / password authority
# ---------------------------------------------------------------------------

class TestUserInfo:
    def test_username_in_url(self):
        row = extract("http://user@example.com")
        assert row["has_userinfo"] == 1
        assert row["has_at_in_authority"] == 1

    def test_username_password(self):
        row = extract("http://user:pass@phishing.com/login")
        assert row["has_userinfo"] == 1

    def test_no_userinfo(self):
        row = extract("https://example.com")
        assert row["has_userinfo"] == 0
        assert row["has_at_in_authority"] == 0


# ---------------------------------------------------------------------------
# Query strings, fragments, percent-encoding
# ---------------------------------------------------------------------------

class TestQueryFragmentEncoding:
    def test_fragment_length(self):
        row = extract("https://example.com/page#section-one")
        assert row["fragment_length"] == len("section-one")

    def test_percent_encoded(self):
        row = extract("https://example.com/search?q=hello%20world%2Ffoo")
        assert row["n_percent_enc"] >= 2

    def test_no_percent_encoded(self):
        row = extract("https://example.com/normal/path")
        assert row["n_percent_enc"] == 0


# ---------------------------------------------------------------------------
# Suspicious tokens
# ---------------------------------------------------------------------------

class TestSuspiciousTokens:
    def test_login_token(self):
        row = extract("http://example.com/login/verify")
        assert row["suspicious_token_count"] >= 2

    def test_no_suspicious_tokens(self):
        row = extract("https://news.ycombinator.com/")
        assert row["suspicious_token_count"] == 0

    def test_case_insensitive(self):
        row1 = extract("http://example.com/LOGIN")
        row2 = extract("http://example.com/login")
        assert row1["suspicious_token_count"] == row2["suspicious_token_count"]


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

class TestDeterminism:
    def test_repeated_calls_identical(self):
        url = "https://secure.example-bank.com/verify?account=1234&login=true#top"
        row1 = extract(url)
        row2 = extract(url)
        assert row1 == row2

    def test_batch_same_as_single(self):
        import pandas as pd
        urls = ["https://example.com", "http://phish.io/login", None]
        batch_df = extract_batch(urls)
        for i, url in enumerate(urls):
            single = extract(url)
            for key in URL_FEATURE_SCHEMA:
                bval = batch_df.iloc[i][key]
                sval = single[key]
                if isinstance(sval, float) and math.isnan(sval):
                    assert math.isnan(float(bval))
                else:
                    assert bval == sval, f"Mismatch at key={key}, url={url}"


# ---------------------------------------------------------------------------
# Schema stability
# ---------------------------------------------------------------------------

class TestSchemaStability:
    URLS = [
        "https://example.com",
        "http://192.168.1.1",
        "ftp://files.example.com/pub",
        "http://user:pw@host.com:8080/p?a=1&b=2#frag",
        None, "", "not-a-url",
        "https://xn--bcher-kva.com",
        "http://[::1]/ipv6",
    ]

    def test_all_urls_produce_same_keys(self):
        keys = set(URL_FEATURE_SCHEMA.keys())
        for url in self.URLS:
            row = extract(url)
            missing = keys - set(row.keys())
            assert not missing, f"URL {url!r} missing keys: {missing}"

    def test_no_extra_keys_from_edge_cases(self):
        expected = set(URL_FEATURE_SCHEMA.keys()) | {"sample_id"}
        import pandas as pd
        df = extract_batch(self.URLS, sample_ids=range(len(self.URLS)))
        extra = set(df.columns) - expected
        assert not extra, f"Unexpected columns: {extra}"
