"""
Tests for the JSON-RPC layer itself -- handle(), not the tool functions.

This file exists because of a bug it would have caught immediately. preflight
used to raise SystemExit on any non-retryable API failure; mcp_server catches
`Exception`, and SystemExit derives from BaseException, so a routine 402 or an
expired token unwound straight out of handle(), out of the read loop, and
killed the server process mid-session. Every tool had a unit test; nothing
tested the layer that turns a tool result into a response, so nothing noticed.

Everything here drives handle() with real JSON-RPC messages and captures what
comes back, with no network and no token.
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))

import preflight
import mcp_server as srv


class ProtocolTestCase(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self._orig_send = srv.send
        srv.send = self.sent.append

    def tearDown(self):
        srv.send = self._orig_send

    def call(self, method, params=None, req_id=1):
        msg = {"jsonrpc": "2.0", "method": method}
        if req_id is not None:
            msg["id"] = req_id
        if params is not None:
            msg["params"] = params
        srv.handle(msg)
        return self.sent

    def tool(self, name, arguments=None):
        self.call("tools/call", {"name": name, "arguments": arguments or {}})
        self.assertEqual(len(self.sent), 1, "expected exactly one response")
        result = self.sent[0]["result"]
        return json.loads(result["content"][0]["text"]), result.get("isError", False)


class HandshakeTests(ProtocolTestCase):
    def test_initialize_returns_server_info_and_tool_capability(self):
        out = self.call("initialize", {"protocolVersion": srv.PROTOCOL_VERSION})[0]
        self.assertEqual(out["id"], 1)
        self.assertEqual(out["result"]["serverInfo"]["name"], srv.SERVER_NAME)
        self.assertIn("tools", out["result"]["capabilities"])

    def test_notifications_get_no_response(self):
        """A JSON-RPC notification has no id and must never be answered --
        a response to one is a protocol violation some clients hard-fail on."""
        self.call("notifications/initialized", req_id=None)
        self.call("notifications/cancelled", {"requestId": 7}, req_id=None)
        self.assertEqual(self.sent, [])

    def test_ping_is_answered(self):
        """Clients use ping as a liveness check; answering -32601 makes a
        healthy server look dead."""
        out = self.call("ping")[0]
        self.assertEqual(out["result"], {})

    def test_unknown_method_is_a_protocol_error(self):
        out = self.call("resources/list")[0]
        self.assertEqual(out["error"]["code"], -32601)

    def test_tools_list_advertises_every_dispatchable_tool(self):
        out = self.call("tools/list")[0]
        names = {t["name"] for t in out["result"]["tools"]}
        self.assertEqual(names, set(srv.DISPATCH))
        for t in out["result"]["tools"]:
            self.assertIn("inputSchema", t)
            self.assertTrue(t["description"].strip())


class ToolCallFramingTests(ProtocolTestCase):
    def test_docs_tool_returns_content_and_is_not_an_error(self):
        payload, is_error = self.tool("list_sections")
        self.assertFalse(is_error)
        self.assertEqual(len(payload["sections"]), 19)
        self.assertEqual(payload["snapshot"], srv.SNAPSHOT)

    def test_unknown_tool_is_a_protocol_error(self):
        out = self.call("tools/call", {"name": "definitely_not_a_tool", "arguments": {}})[0]
        self.assertEqual(out["error"]["code"], -32601)

    def test_tool_returning_an_error_object_sets_is_error(self):
        payload, is_error = self.tool("fetch_doc", {"id": "nope"})
        self.assertTrue(is_error)
        self.assertIn("error", payload)

    def test_rate_limit_response_is_flagged_as_an_error(self):
        """check_generation_status returns {'error': ..., 'retry_after': ...}.
        The old isError check required the dict to contain *only* 'error', so
        this one came back flagged as success."""
        os.environ["VIBE_API_TOKEN"] = "oc_test_token"
        srv._last_poll_at.clear()
        orig = preflight.api_generation_status
        preflight.api_generation_status = lambda token, gid: {"status": "processing"}
        try:
            self.tool("check_generation_status", {"generation_id": 99})
            self.sent.clear()
            payload, is_error = self.tool("check_generation_status", {"generation_id": 99})
        finally:
            preflight.api_generation_status = orig
            del os.environ["VIBE_API_TOKEN"]
            srv._last_poll_at.clear()
        self.assertTrue(is_error)
        self.assertIn("retry_after", payload)


class ServerSurvivesToolFailureTests(ProtocolTestCase):
    """The regression this file was written for."""

    def test_api_error_becomes_tool_content_instead_of_killing_the_server(self):
        os.environ["VIBE_API_TOKEN"] = "oc_test_token"
        orig = preflight.api_whoami

        def boom(token):
            raise preflight.VibeApiError("HTTP 402 from /balance:\ninsufficient balance", status=402)

        preflight.api_whoami = boom
        srv._account_info_cache["data"] = None
        try:
            payload, is_error = self.tool("get_account_info")
        finally:
            preflight.api_whoami = orig
            del os.environ["VIBE_API_TOKEN"]
        self.assertTrue(is_error)
        self.assertEqual(payload["status"], 402)
        self.assertIn("402", payload["error"])

    def test_ambiguous_spend_failure_surfaces_may_have_charged(self):
        """If a /generate call died with the outcome unknown, the model must be
        told so it does not cheerfully retry and pay twice."""
        os.environ["VIBE_API_TOKEN"] = "oc_test_token"
        orig = preflight.api_generate

        def boom(*a, **k):
            raise preflight.VibeApiError("Network error ... UNKNOWN", may_have_charged=True)

        preflight.api_generate = boom
        try:
            payload, is_error = self.tool("execute_generation", {
                "type": "image", "model": "z-image",
                "params": {"prompt": "x"}, "confirm": True,
            })
        finally:
            preflight.api_generate = orig
            del os.environ["VIBE_API_TOKEN"]
        self.assertTrue(is_error)
        self.assertTrue(payload["may_have_charged"])

    def test_unexpected_exception_is_contained(self):
        orig = srv.DISPATCH["list_sections"]
        srv.DISPATCH["list_sections"] = lambda args: (_ for _ in ()).throw(RuntimeError("boom"))
        try:
            payload, is_error = self.tool("list_sections")
        finally:
            srv.DISPATCH["list_sections"] = orig
        self.assertTrue(is_error)
        self.assertIn("RuntimeError", payload["error"])

    def test_malformed_request_does_not_raise(self):
        srv.handle("not a dict")
        srv.handle({})
        srv.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call"})
        self.assertTrue(all(isinstance(m, dict) for m in self.sent))


if __name__ == "__main__":
    unittest.main()
