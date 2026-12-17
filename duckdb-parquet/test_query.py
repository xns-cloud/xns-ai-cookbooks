"""Offline tests: credential resolution and the DuckDB secret. Never reaches a gateway."""

import json
import os
import tempfile
import unittest
from unittest import mock

import query as x

ENV = {"XNS_ENDPOINT": "http://localhost:9000", "XNS_ACCESS_KEY_ID": "a", "XNS_SECRET_ACCESS_KEY": "b"}
CFG = {"endpoint": "https://relayer.example.com:9443", "access_key_id": "k",
       "secret_access_key": "s", "region": "us-east-1"}


class Config(unittest.TestCase):
    def test_env_credentials_win(self):
        with mock.patch.dict(os.environ, ENV, clear=True):
            cfg = x.resolve_config()
        self.assertEqual((cfg["endpoint"], cfg["region"]), ("http://localhost:9000", "us-east-1"))

    def test_credentials_file_profile(self):
        creds = {"active_profile": "lab", "profiles": {"lab": {
            "endpoint": "https://relayer.example.com", "access_key_id": "k", "secret_access_key": "s"}}}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(creds, f)
        try:
            with mock.patch.dict(os.environ, {"XNS_CREDENTIALS_FILE": f.name}, clear=True):
                cfg = x.resolve_config()
        finally:
            os.unlink(f.name)
        self.assertEqual(cfg["endpoint"], "https://relayer.example.com")


class Secret(unittest.TestCase):
    def test_https_endpoint(self):
        sql = x.secret_sql(CFG)
        self.assertIn("ENDPOINT 'relayer.example.com:9443'", sql)
        self.assertIn("USE_SSL true", sql)
        self.assertIn("URL_STYLE 'path'", sql)

    def test_http_endpoint(self):
        sql = x.secret_sql({**CFG, "endpoint": "http://localhost:9000"})
        self.assertIn("ENDPOINT 'localhost:9000'", sql)
        self.assertIn("USE_SSL false", sql)

    def test_quotes_in_keys_are_escaped(self):
        self.assertIn("SECRET 'a''b'", x.secret_sql({**CFG, "secret_access_key": "a'b"}))

    def test_endpoint_without_scheme_is_refused(self):
        with self.assertRaises(ValueError):
            x.secret_sql({**CFG, "endpoint": "relayer.example.com:9443"})


class Expected(unittest.TestCase):
    def test_expected_scan(self):
        self.assertEqual(x.expected_scan(10), (10, 135, 10))
        self.assertEqual(x.expected_scan(1000), (1000, 1498500, 97))


if __name__ == "__main__":
    unittest.main()
