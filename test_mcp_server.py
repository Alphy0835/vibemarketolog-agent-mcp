"""
Offline tests for the MCP server's tool implementations. list_sections /
search_docs / find_endpoint / fetch_doc only touch the committed
docs/index.json + docs/endpoints.json (no network). describe_model and
check_request go through preflight.fetch_capabilities(), which we
monkeypatch to the same dated fixture used by test_preflight.py so the
whole suite stays deterministic and network-free.
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))

import preflight
import mcp_server as srv

FIXTURE = os.path.join(os.path.dirname(__file__), "examples", "capabilities.sample.json")


class MCPServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(FIXTURE, encoding="utf-8") as f:
            cls.caps = json.load(f)
        cls._orig_fetch = preflight.fetch_capabilities
        preflight.fetch_capabilities = lambda force_refresh=False: cls.caps

    @classmethod
    def tearDownClass(cls):
        preflight.fetch_capabilities = cls._orig_fetch

    def test_list_sections_covers_whole_doc(self):
        sections = srv.list_sections()
        self.assertEqual(len(sections), 19)
        self.assertTrue(all({"id", "title", "summary"} <= set(s) for s in sections))

    def test_search_docs_finds_webhook_section_for_signature_query(self):
        out = srv.search_docs("webhook signature verification")
        ids = [r["id"] for r in out["results"]]
        self.assertIn("webhook-callback", ids)

    def test_search_docs_no_hits_returns_hint_not_error(self):
        out = srv.search_docs("qwertyunmatchedgibberish")
        self.assertEqual(out["results"], [])
        self.assertIn("hint", out)

    def test_find_endpoint_locates_balance(self):
        out = srv.find_endpoint("balance")
        self.assertTrue(any(r["path"] == "/balance" for r in out["results"]))

    def test_fetch_doc_roundtrips_a_real_section(self):
        sections = srv.list_sections()
        target = next(s for s in sections if s["id"] == "upload-media")
        doc = srv.fetch_doc(target["id"])
        self.assertIn("POST /upload-media", doc["content"])

    def test_fetch_doc_unknown_id_is_an_error_result(self):
        doc = srv.fetch_doc("not-a-real-section")
        self.assertIn("error", doc)

    def test_describe_model_returns_schema_and_related_doc(self):
        out = srv.describe_model("video", "minimax-h3")
        self.assertEqual(out["spec"]["price"], 222)
        self.assertIsNotNone(out["related_doc"])

    def test_check_request_catches_documented_image_input_mistake(self):
        out = srv.check_request("video", "minimax-h3", {"prompt": "x", "image_input": "https://x/1.jpg"})
        self.assertFalse(out["ok"])
        self.assertTrue(any("image_input" in e for e in out["errors"]))

    def test_dispatch_table_covers_every_advertised_tool(self):
        tool_names = {t["name"] for t in srv.TOOLS}
        self.assertEqual(tool_names, set(srv.DISPATCH.keys()))


if __name__ == "__main__":
    unittest.main()
