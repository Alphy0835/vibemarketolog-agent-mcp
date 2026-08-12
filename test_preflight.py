"""
Offline tests -- no network, no token. Runs against a dated snapshot of
GET /capabilities (examples/capabilities.sample.json, fetched 2026-08-12)
so the suite is deterministic even after the platform ships new models.

Determinism has a price: a stale snapshot makes the suite agree with the past
rather than with the API. The 2026-08-08 snapshot lacked `price_from`, which is
why a live benchmark run -- not these tests -- found the validator rejecting
`strict`. Refresh it alongside the corpus, not only when something breaks.
"""
import hashlib
import hmac
import io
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


class NumericLimitTests(unittest.TestCase):
    """Limits whose value is a bare number used to be checked only against
    strings (length) and arrays (item count) -- a plain numeric parameter fell
    straight through. That is not a cosmetic gap: motion-control-720p bills
    `ceil(min(max(video_duration,3),30)) * 15 RUB` per second and caps
    video_duration_max at 30, and a text model's balance reserve is sized by
    max_tokens. Those are exactly the fields where an unchecked number costs
    money."""

    @classmethod
    def setUpClass(cls):
        with open(FIXTURE, encoding="utf-8") as f:
            cls.caps = json.load(f)

    def test_numeric_scalar_over_max_is_caught(self):
        errors, _, _ = validate(self.caps, "video", "motion-control-720p", {
            "character_image_url": "https://x/1.jpg",
            "reference_video_url": "https://x/1.mp4",
            "video_duration": 600,
        })
        self.assertTrue(any("video_duration" in e and "maximum" in e for e in errors), errors)

    def test_numeric_scalar_within_max_passes(self):
        errors, _, _ = validate(self.caps, "video", "motion-control-720p", {
            "character_image_url": "https://x/1.jpg",
            "reference_video_url": "https://x/1.mp4",
            "video_duration": 10,
        })
        self.assertEqual(errors, [])

    def test_max_tokens_over_model_limit_is_caught(self):
        errors, _, _ = validate(self.caps, "text", "claude-opus-5", {
            "prompt": "hi", "max_tokens": 999999,
        })
        self.assertTrue(any("max_tokens" in e for e in errors), errors)

    def test_min_bound_is_enforced(self):
        """`layers_min: 2` was never checked at all -- the old code only ever
        stripped a `_max` suffix, so `layers_min` was looked up as a field
        name, never found, and skipped."""
        errors, _, _ = validate(self.caps, "image", "seedream-5-pro-layers", {
            "prompt": "x", "layers": 1,
        })
        self.assertTrue(any("layers" in e and "minimum" in e for e in errors), errors)

    def test_booleans_are_not_treated_as_magnitudes(self):
        """bool is an int subclass in Python; `strict: True` must not be
        compared against a numeric cap."""
        errors, _, _ = validate(self.caps, "text", "claude-opus-5", {
            "prompt": "hi", "thinking": True,
        })
        self.assertFalse(any("thinking" in e and "maximum" in e for e in errors), errors)


class UnknownFieldGuidanceTests(unittest.TestCase):
    """An unknown field is the documented #1 mistake class, so the message has
    to be actionable, not just correct: say where the field IS valid."""

    @classmethod
    def setUpClass(cls):
        with open(FIXTURE, encoding="utf-8") as f:
            cls.caps = json.load(f)

    def test_image_input_on_video_points_at_the_right_type(self):
        errors, _, _ = validate(self.caps, "video", "minimax-h3", {
            "prompt": "test", "image_input": "https://x/1.jpg",
        })
        msg = next(e for e in errors if "image_input" in e)
        self.assertIn("type='image'", msg)

    def test_typo_gets_a_did_you_mean(self):
        errors, _, _ = validate(self.caps, "video", "minimax-h3", {
            "prompt": "test", "aspect_ration": "16:9",
        })
        msg = next(e for e in errors if "aspect_ration" in e)
        self.assertIn("aspect_ratio", msg)

    def test_non_dict_params_is_an_error_not_a_crash(self):
        errors, _, _ = validate(self.caps, "image", "z-image", ["prompt"])
        self.assertTrue(any("must be a JSON object" in e for e in errors))

    def test_strict_in_params_is_not_an_unknown_field(self):
        """Regression, found by the benchmark against a live agent: `strict`
        is a body-level field (api_generate puts it next to type/model), not a
        model field. Calling it unknown told the agent to delete the one flag
        that stops a wrong request from being billed -- the validator arguing
        against the repo's own advice."""
        errors, _, _ = validate(self.caps, "video", "minimax-h3", {
            "prompt": "test", "strict": True,
        })
        self.assertEqual([e for e in errors if "strict" in e], [])

    def test_callback_url_in_params_is_not_an_unknown_field(self):
        errors, _, _ = validate(self.caps, "video", "minimax-h3", {
            "prompt": "test", "callback_url": "https://example.com/hook",
        })
        self.assertEqual([e for e in errors if "callback_url" in e], [])

    def test_body_control_fields_are_exactly_the_ones_api_generate_adds(self):
        """If api_generate learns a new body-level field, this list has to
        learn it too, or the validator starts calling it unknown again."""
        import inspect
        src = inspect.getsource(preflight.api_generate)
        for field in preflight.BODY_CONTROL_FIELDS:
            self.assertIn(f'body["{field}"]', src, f"{field} is not set by api_generate")

    def test_capabilities_still_omits_the_body_control_fields(self):
        """A ratchet on someone else's bug, not ours.

        BODY_CONTROL_FIELDS exists because GET /capabilities recommends
        strict=true in prose while listing it in no model's schema -- see
        FINDINGS.md #1 in the docs repo. If the platform fixes that, this test
        fails, and the right response is to update FINDINGS.md (and possibly
        drop the workaround), not to delete the assertion."""
        declared = {
            f for models in self.caps["models"].values() for spec in models.values()
            for f in set(spec.get("required", [])) | set(spec.get("optional", []))
        }
        still_missing = preflight.BODY_CONTROL_FIELDS - declared
        self.assertEqual(
            still_missing, preflight.BODY_CONTROL_FIELDS,
            "capabilities now declares some body-level fields -- update FINDINGS.md #1",
        )

    def test_type_inside_params_warns_that_it_overrides(self):
        """Not an error -- it lands in the same body -- but it silently wins
        over the type argument, which is worth hearing about."""
        errors, warnings, _ = validate(self.caps, "video", "minimax-h3", {
            "prompt": "test", "type": "image",
        })
        self.assertEqual([e for e in errors if "'type'" in e], [])
        self.assertTrue(any("overrides" in w for w in warnings), warnings)


class NetworkRetryTests(unittest.TestCase):
    """Retry policy. Idempotent calls retry on connection-level failures and
    on 429/503. A call that spends balance does NOT: a timeout or a dropped
    connection can happen *after* the server accepted, ran and billed the
    request, so retrying it automatically is a duplicate-charge generator.
    (POST /generate with type=text is synchronous and can legitimately run for
    minutes -- a timeout there is expected, not exceptional.) 429 stays
    retryable even for spending calls: a rate-limited request is rejected
    before it does any work."""

    def setUp(self):
        self._orig_urlopen = preflight.urllib.request.urlopen
        self._orig_sleep = preflight.time.sleep
        preflight.time.sleep = lambda seconds: None  # don't actually wait in tests

    def tearDown(self):
        preflight.urllib.request.urlopen = self._orig_urlopen
        preflight.time.sleep = self._orig_sleep

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b'{"ok": true}'

    def test_retries_on_connection_error_then_succeeds(self):
        calls = {"n": 0}

        def fake_urlopen(req, timeout=20):
            calls["n"] += 1
            if calls["n"] < 3:
                raise urllib.error.URLError("connection reset")
            return self.FakeResponse()

        preflight.urllib.request.urlopen = fake_urlopen
        result = preflight._http_json("GET", "https://lk.vibemarketolog.ru/api/agent/me")
        self.assertEqual(result, {"ok": True})
        self.assertEqual(calls["n"], 3)

    def test_spending_call_is_never_retried_on_a_network_error(self):
        calls = {"n": 0}

        def fake_urlopen(req, timeout=20):
            calls["n"] += 1
            raise TimeoutError("read timed out")

        preflight.urllib.request.urlopen = fake_urlopen
        with self.assertRaises(preflight.VibeApiError) as ctx:
            preflight._http_json(
                "POST", "https://lk.vibemarketolog.ru/api/agent/generate",
                payload={"type": "image"}, spends=True,
            )
        self.assertEqual(calls["n"], 1)  # exactly one request left the machine
        self.assertTrue(ctx.exception.may_have_charged)
        self.assertIn("UNKNOWN", str(ctx.exception))

    def test_api_generate_marks_itself_as_spending(self):
        """Wiring check: the guard above is worthless if the real call site
        forgets to pass spends=True."""
        seen = {}

        def fake_http_json(method, url, payload=None, headers=None, timeout=None, spends=False):
            seen.update(method=method, url=url, spends=spends, timeout=timeout)
            return {"generation_id": 1}

        orig = preflight._http_json
        preflight._http_json = fake_http_json
        try:
            preflight.api_generate("oc_x", "image", "z-image", {"prompt": "x"})
        finally:
            preflight._http_json = orig
        self.assertTrue(seen["spends"])
        self.assertEqual(seen["timeout"], preflight.GENERATE_TIMEOUT)

    def test_spending_call_still_retries_on_429(self):
        calls = {"n": 0}

        def fake_urlopen(req, timeout=20):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b'{"retry_after": 1}'))
            return self.FakeResponse()

        preflight.urllib.request.urlopen = fake_urlopen
        result = preflight._http_json(
            "POST", "https://lk.vibemarketolog.ru/api/agent/generate",
            payload={"type": "image"}, spends=True,
        )
        self.assertEqual(result, {"ok": True})
        self.assertEqual(calls["n"], 2)

    def test_failure_raises_vibeapierror_not_systemexit(self):
        """The whole point of the exception type: tools/mcp_server.py catches
        Exception, and SystemExit is not one -- a 402 used to kill the server
        process instead of returning a tool error."""
        def fake_urlopen(req, timeout=20):
            raise urllib.error.HTTPError(
                req.full_url, 402, "Payment Required", {}, io.BytesIO(b'{"error": "insufficient balance"}'))

        preflight.urllib.request.urlopen = fake_urlopen
        with self.assertRaises(preflight.VibeApiError) as ctx:
            preflight._http_json("GET", "https://lk.vibemarketolog.ru/api/agent/balance")
        self.assertEqual(ctx.exception.status, 402)
        self.assertNotIsInstance(ctx.exception, SystemExit)
        self.assertIn("insufficient balance", str(ctx.exception))

    def test_http_error_with_no_body_still_reports_its_status(self):
        """An error response can have no payload at all -- a 402 from the app,
        a 502 from a proxy. On Python 3.8, .read() on such an HTTPError raises
        KeyError from inside tempfile instead of returning b"", which would
        lose the status code we are trying to report. Caught by CI on 3.8,
        never locally on 3.13."""
        def fake_urlopen(req, timeout=20):
            raise urllib.error.HTTPError(req.full_url, 502, "Bad Gateway", {}, None)

        preflight.urllib.request.urlopen = fake_urlopen
        with self.assertRaises(preflight.VibeApiError) as ctx:
            preflight._http_json("GET", "https://lk.vibemarketolog.ru/api/agent/balance")
        self.assertEqual(ctx.exception.status, 502)


class CapabilitiesFetchTests(unittest.TestCase):
    def test_commands_that_do_not_validate_a_body_skip_capabilities(self):
        """`balance` or `status` fetching the model catalog first is a pointless
        round-trip and an extra way for an unrelated command to fail."""
        self.assertNotIn("balance", preflight.NEEDS_CAPABILITIES)
        self.assertNotIn("status", preflight.NEEDS_CAPABILITIES)
        self.assertNotIn("whoami", preflight.NEEDS_CAPABILITIES)
        self.assertIn("check", preflight.NEEDS_CAPABILITIES)
        self.assertIn("generate", preflight.NEEDS_CAPABILITIES)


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
