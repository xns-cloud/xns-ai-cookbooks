"""Offline tests: credential resolution, the filesystem arguments and the checkpoint check. Never reaches a gateway."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import ray_data as x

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


class FilesystemArgs(unittest.TestCase):
    def cfg(self, endpoint):
        return {"endpoint": endpoint, "access_key_id": "a", "secret_access_key": "b", "region": "us-east-1"}

    def test_url_splits_into_host_and_scheme(self):
        args = x.filesystem_args(self.cfg("http://localhost:9000"))
        self.assertEqual((args["endpoint_override"], args["scheme"]), ("localhost:9000", "http"))

    def test_bare_host_defaults_to_https(self):
        args = x.filesystem_args(self.cfg("relayer.example.com:9443"))
        self.assertEqual((args["endpoint_override"], args["scheme"]), ("relayer.example.com:9443", "https"))


class Checkpoint(unittest.TestCase):
    def test_weights_round_trip_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            x.save_weights(d, 4096, 3)
            self.assertTrue(x.weights_intact(d))
            self.assertEqual(Path(d, "step").read_text(), "3")
            Path(d, "weights.bin").write_bytes(b"\0" * 4096)
            self.assertFalse(x.weights_intact(d))


if __name__ == "__main__":
    unittest.main()
