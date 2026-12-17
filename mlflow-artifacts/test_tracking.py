"""Offline tests: credential resolution and the environment MLflow reads. Never reaches a gateway."""

import json
import os
import tempfile
import unittest
from unittest import mock

import tracking as x

ENV = {"XNS_ENDPOINT": "http://localhost:9000", "XNS_ACCESS_KEY_ID": "a", "XNS_SECRET_ACCESS_KEY": "b"}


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


class Environment(unittest.TestCase):
    def test_use_xns_sets_what_mlflow_reads(self):
        with mock.patch.dict(os.environ, ENV, clear=True):
            x.use_xns()
            self.assertEqual(os.environ["MLFLOW_S3_ENDPOINT_URL"], "http://localhost:9000")
            self.assertEqual(os.environ["AWS_ACCESS_KEY_ID"], "a")
            self.assertEqual(os.environ["AWS_RETRY_MODE"], "adaptive")
            self.assertEqual(os.environ["AWS_MAX_ATTEMPTS"], "10")

    def test_use_xns_keeps_your_retry_settings(self):
        with mock.patch.dict(os.environ, {**ENV, "AWS_RETRY_MODE": "standard"}, clear=True):
            x.use_xns()
            self.assertEqual(os.environ["AWS_RETRY_MODE"], "standard")


if __name__ == "__main__":
    unittest.main()
