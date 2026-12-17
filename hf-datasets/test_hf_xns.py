"""Offline tests: credential resolution and the storage_options datasets receives."""

import json
import os
import tempfile
import unittest
from unittest import mock

import hf_xns

ENV = {"XNS_ENDPOINT": "http://localhost:9000", "XNS_ACCESS_KEY_ID": "env-key",
       "XNS_SECRET_ACCESS_KEY": "env-secret"}


class ResolveConfig(unittest.TestCase):
    def test_environment_wins(self):
        with mock.patch.dict(os.environ, ENV, clear=True):
            cfg = hf_xns.resolve_config()
        self.assertEqual(cfg["access_key_id"], "env-key")
        self.assertEqual(cfg["region"], "us-east-1")

    def test_credentials_file_profile(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"active_profile": "lab", "profiles": {"lab": {
                "endpoint": "http://relayer:9000", "access_key_id": "file-key",
                "secret_access_key": "file-secret", "region": "eu-west-1"}}}, f)
        self.addCleanup(os.unlink, f.name)
        with mock.patch.dict(os.environ, {"XNS_CREDENTIALS_FILE": f.name}, clear=True):
            cfg = hf_xns.resolve_config()
        self.assertEqual(cfg["endpoint"], "http://relayer:9000")
        self.assertEqual(cfg["region"], "eu-west-1")


class StorageOptions(unittest.TestCase):
    def test_shape_s3fs_expects(self):
        with mock.patch.dict(os.environ, ENV, clear=True):
            opts = hf_xns.storage_options()
        self.assertEqual(opts["key"], "env-key")
        self.assertEqual(opts["secret"], "env-secret")
        self.assertEqual(opts["client_kwargs"]["endpoint_url"], "http://localhost:9000")
        self.assertEqual(opts["config_kwargs"]["s3"]["addressing_style"], "path")
        self.assertEqual(opts["config_kwargs"]["retries"]["max_attempts"], 10)


if __name__ == "__main__":
    unittest.main()
