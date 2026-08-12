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
        out = srv.list_sections()
        self.assertEqual(len(out["sections"]), 19)
        self.assertTrue(all({"id", "title", "summary"} <= set(s) for s in out["sections"]))
        self.assertTrue(out["snapshot"])  # agents must be able to see how stale this is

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
        target = next(s for s in srv.list_sections()["sections"] if s["id"] == "upload-media")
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


class AuthenticatedToolsTests(unittest.TestCase):
    """execute_generation / upload_media / get_account_info / check_generation_status /
    webhook_test all read VIBE_API_TOKEN from the environment -- never from a tool
    argument -- and must fail closed (an error object, not a network call) when it's
    missing. Kept offline: real API calls (preflight.api_*) are monkeypatched so these
    tests never hit the network or need a real token."""

    def setUp(self):
        self._had_token = "VIBE_API_TOKEN" in os.environ
        self._old_token = os.environ.pop("VIBE_API_TOKEN", None)

    def tearDown(self):
        if self._had_token:
            os.environ["VIBE_API_TOKEN"] = self._old_token

    def test_get_account_info_without_token_is_an_error_result(self):
        self.assertIn("error", srv.get_account_info())

    def test_upload_media_without_token_is_an_error_result(self):
        self.assertIn("error", srv.upload_media("./whatever.png"))

    def test_check_generation_status_without_token_is_an_error_result(self):
        self.assertIn("error", srv.check_generation_status(5811))

    def test_webhook_test_without_token_is_an_error_result(self):
        self.assertIn("error", srv.webhook_test("https://example.com/webhook"))

    def test_execute_generation_refuses_without_confirm(self):
        out = srv.execute_generation("image", "z-image", {"prompt": "x"}, False)
        self.assertIn("error", out)

    def test_execute_generation_without_token_is_an_error_result(self):
        out = srv.execute_generation("image", "z-image", {"prompt": "x"}, True)
        self.assertIn("error", out)

    def test_execute_generation_validates_locally_before_any_network_call(self):
        os.environ["VIBE_API_TOKEN"] = "oc_test_token"
        called = []
        orig = preflight.api_generate
        preflight.api_generate = lambda *a, **k: called.append((a, k)) or {"should": "not run"}
        try:
            out = srv.execute_generation("video", "minimax-h3", {"image_input": "https://x/1.jpg"}, True)
        finally:
            preflight.api_generate = orig
            del os.environ["VIBE_API_TOKEN"]
        self.assertFalse(out["ok"])
        self.assertTrue(any("image_input" in e for e in out["errors"]))
        self.assertEqual(called, [])  # local validation failed -> /generate must never be called

    def test_check_generation_status_rate_limited_on_rapid_repeat(self):
        os.environ["VIBE_API_TOKEN"] = "oc_test_token"
        srv._last_poll_at.clear()
        calls = []
        orig = preflight.api_generation_status
        preflight.api_generation_status = lambda token, gid: (calls.append(gid) or {"status": "processing"})
        orig_time, fake_now = srv.time.time, [1000.0]
        srv.time.time = lambda: fake_now[0]
        try:
            first = srv.check_generation_status(42)
            second = srv.check_generation_status(42)  # same instant -- must be rejected
        finally:
            preflight.api_generation_status = orig
            srv.time.time = orig_time
            del os.environ["VIBE_API_TOKEN"]
            srv._last_poll_at.clear()
        self.assertEqual(first, {"status": "processing"})
        self.assertIn("error", second)
        self.assertIn("retry_after", second)
        self.assertEqual(calls, [42])  # the real API call only happened once

    def test_check_generation_status_allows_call_after_min_interval_elapses(self):
        os.environ["VIBE_API_TOKEN"] = "oc_test_token"
        srv._last_poll_at.clear()
        orig = preflight.api_generation_status
        preflight.api_generation_status = lambda token, gid: {"status": "complete"}
        orig_time, fake_now = srv.time.time, [1000.0]
        srv.time.time = lambda: fake_now[0]
        try:
            srv.check_generation_status(42)
            fake_now[0] += srv.GENERATION_POLL_MIN_INTERVAL + 0.1
            second = srv.check_generation_status(42)
        finally:
            preflight.api_generation_status = orig
            srv.time.time = orig_time
            del os.environ["VIBE_API_TOKEN"]
            srv._last_poll_at.clear()
        self.assertEqual(second, {"status": "complete"})

    def test_get_account_info_is_cached_within_ttl(self):
        os.environ["VIBE_API_TOKEN"] = "oc_test_token"
        srv._account_info_cache["data"] = None
        srv._account_info_cache["at"] = 0.0
        calls = {"n": 0}
        orig_whoami, orig_balance = preflight.api_whoami, preflight.api_balance
        preflight.api_whoami = lambda token: (calls.__setitem__("n", calls["n"] + 1) or {"me": True})
        preflight.api_balance = lambda token: {"balance": 100}
        try:
            srv.get_account_info()
            srv.get_account_info()  # within TTL -- must not call api_whoami again
        finally:
            preflight.api_whoami, preflight.api_balance = orig_whoami, orig_balance
            del os.environ["VIBE_API_TOKEN"]
            srv._account_info_cache["data"] = None
        self.assertEqual(calls["n"], 1)

    def test_execute_generation_invalidates_account_info_cache(self):
        os.environ["VIBE_API_TOKEN"] = "oc_test_token"
        srv._account_info_cache["data"] = {"me": "stale"}
        srv._account_info_cache["at"] = srv.time.time()
        orig_generate = preflight.api_generate
        preflight.api_generate = lambda *a, **k: {"status": "processing", "generation_id": 1}
        try:
            srv.execute_generation(
                "video", "minimax-h3",
                {"prompt": "test", "h3_mode": "image", "reference_image_urls": ["https://x/1.jpg", "https://x/2.jpg"]},
                True,
            )
        finally:
            preflight.api_generate = orig_generate
            del os.environ["VIBE_API_TOKEN"]
        self.assertIsNone(srv._account_info_cache["data"])

    def test_execute_generation_calls_api_generate_when_valid_and_confirmed(self):
        os.environ["VIBE_API_TOKEN"] = "oc_test_token"
        orig = preflight.api_generate
        preflight.api_generate = lambda token, type_, model, params, strict=False, callback_url=None: {
            "status": "processing", "generation_id": 1, "token_seen": token,
        }
        try:
            out = srv.execute_generation(
                "video", "minimax-h3",
                {"prompt": "test", "h3_mode": "image", "reference_image_urls": ["https://x/1.jpg", "https://x/2.jpg"]},
                True,
            )
        finally:
            preflight.api_generate = orig
            del os.environ["VIBE_API_TOKEN"]
        self.assertTrue(out["ok"])
        self.assertEqual(out["response"]["generation_id"], 1)
        self.assertEqual(out["response"]["token_seen"], "oc_test_token")


if __name__ == "__main__":
    unittest.main()
