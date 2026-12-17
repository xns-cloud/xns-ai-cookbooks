"""Offline tests: the corpus, the client settings and the download counter. Never reaches a gateway."""

import unittest
from types import SimpleNamespace

import loaders as x


class Corpus(unittest.TestCase):
    def test_documents_are_distinct_and_stable(self):
        docs = x.corpus(50)
        self.assertEqual(len(set(docs.values())), 50)
        self.assertEqual(docs, x.corpus(50))

    def test_keys_are_text_files_under_docs(self):
        self.assertTrue(all(k.startswith("docs/") and k.endswith(".txt") for k in x.corpus(20)))


class Client(unittest.TestCase):
    def test_path_style_and_adaptive_retries(self):
        cfg = SimpleNamespace(endpoint="http://localhost:9000", access_key_id="a", secret_access_key="b", region=None)
        s3 = x.client(cfg)
        self.assertEqual(s3.meta.config.s3["addressing_style"], "path")
        self.assertEqual(s3.meta.config.retries["mode"], "adaptive")
        self.assertEqual(s3.meta.region_name, "us-east-1")

    def test_get_counter_counts_calls(self):
        counter = x.GetCounter()
        counter(response=None)
        counter()
        self.assertEqual(counter.count, 2)


if __name__ == "__main__":
    unittest.main()
