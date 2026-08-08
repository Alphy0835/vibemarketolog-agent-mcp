"""
Offline tests -- no network, no token. Runs against a dated snapshot of
GET /capabilities (examples/capabilities.sample.json, fetched 2026-08-08)
so the suite is deterministic even after the platform ships new models.
"""
import json
import os
import unittest

from preflight import validate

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


if __name__ == "__main__":
    unittest.main()
