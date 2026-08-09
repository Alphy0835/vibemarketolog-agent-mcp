"""
Offline tests -- no network, no token. Runs against a dated snapshot of
GET /capabilities (examples/capabilities.sample.json, fetched 2026-08-08)
so the suite is deterministic even after the platform ships new models.
"""
import hashlib
import hmac
import json
import os
import unittest
import urllib.error

import preflight
from preflight import build_parser, validate, verify_webhook_signature

FIXTURE = os.path.join(os.path.dirname(__file__), "examples", "capabilities.sample.json")


class PreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(FIXTURE, encoding="utf-8") as f:
            cls.caps = json.load(f)

    def check(self, type_, model, params):
        return validate(self.caps, type_, model, params)

    def test_valid_request_passes(self):
        errors, warnings, hint = self.check(
            "video",
            "minimax-h3",
            {
                "prompt": "a coffee cup steaming on a wooden table",
                "h3_mode": "image",
                "reference_image_urls": ["https://x/1.jpg", "https://x/2.jpg"],
            },
        )
        self.assertEqual(errors, [])

    def test_documented_image_input_on_video_mistake_is_caught(self):
        """The exact failure mode the docs call out as the #1 agent mistake:
        image_input is an image-model field; sending it to a video model
        does not error server-side, it silently runs text-to-video and
        still bills. Preflight must catch it before any network call."""
        errors, warnings, hint = self.check(
            "video", "minimax-h3", {"prompt": "test", "image_input": "https://x/1.jpg"}
        )
        self.assertTrue(any("image_input" in e for e in errors))

    def test_missing_required_field(self):
        errors, warnings, hint = self.check("video", "minimax-h3", {"h3_mode": "text"})
        self.assertTrue(any("missing required field 'prompt'" in e for e in errors))

    def test_bad_enum_value(self):
        errors, warnings, hint = self.check(
            "video", "minimax-h3", {"prompt": "test", "h3_mode": "not-a-real-mode"}
        )
        self.assertTrue(any("h3_mode" in e for e in errors))

    def test_prompt_length_limit(self):
        errors, warnings, hint = self.check("image", "qwen-image-3", {"prompt": "x" * 900})
        self.assertTrue(any("900 chars, limit is 800" in e for e in errors))

    def test_mutually_exclusive_fields(self):
        errors, warnings, hint = self.check(
            "video",
            "seedance-2",
            {
                "prompt": "test",
                "first_frame_url": "https://x/1.jpg",
                "reference_image_urls": ["https://x/2.jpg"],
            },
        )
        self.assertTrue(any("mutually exclusive" in e for e in errors))

    def test_unknown_model(self):
        errors, warnings, hint = self.check("video", "not-a-real-model", {})
        self.assertTrue(any("Unknown model" in e for e in errors))

    def test_unknown_type(self):
        errors, warnings, hint = self.check("smell", "x", {})
        self.assertTrue(any("Unknown type" in e for e in errors))


class WebhookSignatureTests(unittest.TestCase):
    """Matches the docs' 'Верификация подписи' recipe exactly:
    signature = hex(hmac_sha256(raw_body_bytes, webhook_secret))."""

    def test_valid_signature_verifies(self):
        secret = "whsec_test_1234"
        body = json.dumps({"event": "generation.complete", "generation_id": 5811}).encode("utf-8")
        signature = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        self.assertTrue(verify_webhook_signature(secret, body, signature))

    def test_tampered_body_fails_verification(self):
        secret = "whsec_test_1234"
        body = json.dumps({"event": "generation.complete", "generation_id": 5811}).encode("utf-8")
        signature = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        tampered = json.dumps({"event": "generation.complete", "generation_id": 9999}).encode("utf-8")
        self.assertFalse(verify_webhook_signature(secret, tampered, signature))

    def test_wrong_secret_fails_verification(self):
        body = json.dumps({"event": "generation.complete", "generation_id": 5811}).encode("utf-8")
        signature = hmac.new(b"whsec_test_1234", body, hashlib.sha256).hexdigest()
        self.assertFalse(verify_webhook_signature("whsec_wrong_secret", body, signature))


class NetworkRetryTests(unittest.TestCase):
    """_http_json must retry on connection-level failures (URLError/timeout),
    not just HTTP 429/503 -- and must warn about ambiguous billing state
    specifically for POST /generate, since a network failure there leaves the
    caller unsure whether the server already ran (and charged) the request."""

    def setUp(self):
        self._orig_urlopen = preflight.urllib.request.urlopen
        self._orig_sleep = preflight.time.sleep
        preflight.time.sleep = lambda seconds: None  # don't actually wait in tests

    def tearDown(self):
        preflight.urllib.request.urlopen = self._orig_urlopen
        preflight.time.sleep = self._orig_sleep

    def test_retries_on_connection_error_then_succeeds(self):
        calls = {"n": 0}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return b'{"ok": true}'

        def fake_urlopen(req, timeout=20):
            calls["n"] += 1
            if calls["n"] < 3:
                raise urllib.error.URLError("connection reset")
            return FakeResponse()

        preflight.urllib.request.urlopen = fake_urlopen
        result = preflight._http_json("GET", "https://lk.vibemarketolog.ru/api/agent/me")
        self.assertEqual(result, {"ok": True})
        self.assertEqual(calls["n"], 3)

    def test_gives_up_after_max_attempts_with_ambiguous_billing_note_for_generate(self):
        def fake_urlopen(req, timeout=20):
            raise urllib.error.URLError("connection reset")

        preflight.urllib.request.urlopen = fake_urlopen
        with self.assertRaises(SystemExit) as ctx:
            preflight._http_json(
                "POST", "https://lk.vibemarketolog.ru/api/agent/generate", payload={"type": "image"}
            )
        self.assertIn("may or may not have reached", str(ctx.exception))

    def test_gives_up_after_max_attempts_without_billing_note_for_non_generate_call(self):
        def fake_urlopen(req, timeout=20):
            raise urllib.error.URLError("connection reset")

        preflight.urllib.request.urlopen = fake_urlopen
        with self.assertRaises(SystemExit) as ctx:
            preflight._http_json("GET", "https://lk.vibemarketolog.ru/api/agent/balance")
        self.assertNotIn("may or may not have reached", str(ctx.exception))


class CLIDefaultsTests(unittest.TestCase):
    """--strict on `generate` now defaults to True, matching the platform's own
    recommended safety default and the MCP tool's execute_generation default --
    previously the CLI silently shipped a less-safe default than the MCP tool."""

    def test_strict_defaults_true_for_generate(self):
        args = build_parser().parse_args(["generate", "--type", "image", "--model", "z-image"])
        self.assertTrue(args.strict)

    def test_no_strict_flag_disables_it(self):
        args = build_parser().parse_args(
            ["generate", "--type", "image", "--model", "z-image", "--no-strict"]
        )
        self.assertFalse(args.strict)


if __name__ == "__main__":
    unittest.main()
