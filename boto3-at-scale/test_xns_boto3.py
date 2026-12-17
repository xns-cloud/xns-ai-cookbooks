"""Offline tests: the settings and the retry counter. Never reaches a gateway."""

import os
import unittest
from unittest import mock

import xns_boto3 as x


class Settings(unittest.TestCase):
    def test_client_config(self):
        c = x.client_config()
        self.assertEqual(c.signature_version, "s3v4")
        self.assertEqual(c.s3, {"addressing_style": "path"})
        self.assertEqual(c.retries, {"mode": "adaptive", "max_attempts": 10})
        self.assertEqual(c.max_pool_connections, 64)

    def test_read_asks_for_whole_blocks(self):
        self.assertEqual(x.BLOCK, 320 * 1024 * 1024)
        self.assertEqual(x.READ.multipart_chunksize, x.BLOCK)
        self.assertEqual(x.READ.multipart_threshold, x.BLOCK)

    def test_upload_stays_under_the_relayer_cap(self):
        self.assertLessEqual(x.UPLOAD.max_concurrency, 32)

    def test_env_credentials_win(self):
        env = {"XNS_ENDPOINT": "http://localhost:9000", "XNS_ACCESS_KEY_ID": "a", "XNS_SECRET_ACCESS_KEY": "b"}
        with mock.patch.dict(os.environ, env, clear=False):
            cfg = x.resolve_config()
        self.assertEqual(cfg["endpoint"], "http://localhost:9000")
        self.assertEqual(cfg["region"], os.environ.get("XNS_REGION", "us-east-1"))


class Counter(unittest.TestCase):
    def test_counts_only_slowdown(self):
        c = x.SlowDownCounter()
        c(response=(None, {"Error": {"Code": "SlowDown"}}))
        c(response=(None, {"Error": {"Code": "InternalError"}}))
        c(response=None)
        c(response=(None, {}))
        self.assertEqual(c.count, 1)


if __name__ == "__main__":
    unittest.main()
