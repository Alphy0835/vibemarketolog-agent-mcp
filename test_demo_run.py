"""
Offline tests for examples/demo_run.py.

The demo is a deliverable: it is what someone runs with a real token to see the
whole chain work. A demo that crashes on step 6 is worse than no demo, and the
only way to find that out without spending money is to run it against
monkeypatched API functions -- which is what happens here. Nothing below
touches the network or needs a token.
"""
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import preflight

_spec = importlib.util.spec_from_file_location("demo_run", os.path.join(ROOT, "examples", "demo_run.py"))
demo_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo_run)

FIXTURE = os.path.join(ROOT, "examples", "capabilities.sample.json")


class RunsDirectoryHonestyTests(unittest.TestCase):
    """The docs may not claim generations that are not on disk.

    ROADMAP said "в examples/runs/ пока прогоны по image" while the directory
    had never existed in the repo's history. Nobody lied on purpose -- the text
    described the intended state and was never revisited. That is exactly how a
    repository about honest measurement ends up advertising work it did not do,
    so the claim is now checked against the filesystem instead of trusted.
    """

    RUNS = os.path.join(ROOT, "examples", "runs")

    def _run_dirs(self):
        if not os.path.isdir(self.RUNS):
            return []
        return [d for d in os.listdir(self.RUNS)
                if os.path.isdir(os.path.join(self.RUNS, d)) and not d.startswith(".")]

    def _read(self, *parts):
        with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
            return f.read()

    def test_docs_admit_the_runs_directory_is_empty(self):
        if self._run_dirs():
            self.skipTest("real runs exist now -- the other test covers this case")
        self.assertIn("Пока пусто", self._read("examples", "README.md"),
                      "examples/runs is empty; examples/README.md must say so")
        self.assertIn("пуст", self._read("ROADMAP.md"),
                      "examples/runs is empty; ROADMAP must say so")

    def test_docs_stop_saying_empty_once_a_run_lands(self):
        """The mirror image: a stale 'пока пусто' after a real run is the same
        failure pointed the other way."""
        if not self._run_dirs():
            self.skipTest("no runs yet -- the other test covers this case")
        self.assertNotIn("Пока пусто", self._read("examples", "README.md"),
                         "a real run exists; drop the 'empty' notice")


class RedactionTests(unittest.TestCase):
    """The transcript gets committed. A token must not be able to reach it."""

    def test_api_token_is_scrubbed_from_strings(self):
        text = "Authorization: Bearer oc_live_abcdef1234567890 failed"
        self.assertNotIn("oc_live_abcdef1234567890", demo_run._redact(text))

    def test_webhook_secret_is_scrubbed(self):
        self.assertNotIn("whsec_abcdef1234567890",
                         demo_run._redact({"note": "secret whsec_abcdef1234567890"})["note"])

    def test_credential_keys_are_dropped_whatever_their_value(self):
        out = demo_run._redact({"webhook_secret": "plain", "token": "plain", "prompt": "keep me"})
        self.assertEqual(out["webhook_secret"], "<redacted>")
        self.assertEqual(out["token"], "<redacted>")
        self.assertEqual(out["prompt"], "keep me")

    def test_nested_structures_are_walked(self):
        out = demo_run._redact({"steps": [{"result": {"h": "Bearer oc_zzzzzzzzzzzz"}}]})
        self.assertNotIn("oc_zzzzzzzzzzzz", json.dumps(out))

    def test_result_urls_survive_redaction(self):
        url = "https://lk.vibemarketolog.ru/media/abc123.png"
        self.assertEqual(demo_run._redact(url), url)


class ResultUrlTests(unittest.TestCase):
    def test_finds_a_url_nested_anywhere_in_the_status_payload(self):
        status = {"status": "complete", "result": {"files": [{"url": "https://x/y.png"}]}}
        self.assertEqual(demo_run._find_result_url(status), "https://x/y.png")

    def test_returns_none_when_there_is_nothing_to_download(self):
        self.assertIsNone(demo_run._find_result_url({"status": "error", "error_message": "nope"}))

    def test_extension_is_taken_from_the_url_then_the_type(self):
        self.assertEqual(demo_run._extension_for("https://x/y.mp4?sig=1", "video"), ".mp4")
        self.assertEqual(demo_run._extension_for("https://x/opaque-id", "voice"), ".mp3")


class ForeignFieldTests(unittest.TestCase):
    """The demo must demonstrate a *real* mistake for whatever model it is
    pointed at -- a hardcoded image_input would be a no-op (or a lie) on an
    image model, where that field is perfectly valid."""

    @classmethod
    def setUpClass(cls):
        with open(FIXTURE, encoding="utf-8") as f:
            cls.caps = json.load(f)

    def test_video_target_uses_the_documented_image_input_case(self):
        field, _ = demo_run._pick_foreign_field(self.caps, "video", "minimax-h3")
        self.assertEqual(field, "image_input")

    def test_chosen_field_is_never_valid_for_the_target_model(self):
        for type_, models in self.caps["models"].items():
            for model, spec in list(models.items())[:6]:
                field, _ = demo_run._pick_foreign_field(self.caps, type_, model)
                own = set(spec.get("required", [])) | set(spec.get("optional", []))
                self.assertNotIn(field, own, f"{type_}/{model} -> {field}")

    def test_chosen_field_is_real_somewhere_else(self):
        import preflight as pf
        for type_, model in [("image", "z-image"), ("voice", "el-tts-turbo"), ("music", None)]:
            models = self.caps["models"].get(type_) or {}
            model = model or next(iter(models))
            if model not in models:
                continue
            field, _ = demo_run._pick_foreign_field(self.caps, type_, model)
            self.assertTrue(pf._where_else_is_field(self.caps, field, type_, model),
                            f"{field} is not real anywhere -- that is a typo demo, not a wrong-model demo")


class FullRunTests(unittest.TestCase):
    """Drive main() end to end with every API call stubbed."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self._orig_runs = demo_run.RUNS_DIR
        demo_run.RUNS_DIR = self.tmp
        with open(FIXTURE, encoding="utf-8") as f:
            caps = json.load(f)
        self._orig = {name: getattr(preflight, name) for name in
                      ("fetch_capabilities", "api_whoami", "api_balance", "api_estimate",
                       "api_generate", "poll_generation_status")}
        self.balances = [{"balance": 500}, {"balance": 497}]
        preflight.fetch_capabilities = lambda force_refresh=False: caps
        preflight.api_whoami = lambda token: {"token_id": 1, "scopes": ["generate"]}
        preflight.api_balance = lambda token: self.balances.pop(0) if self.balances else {"balance": 497}
        preflight.api_estimate = lambda *a, **k: {"valid": True, "estimated_cost_rub": 3}
        preflight.api_generate = lambda *a, **k: {"status": "processing", "generation_id": 4242}
        preflight.poll_generation_status = lambda *a, **k: {
            "status": "complete", "cost": 3, "result": {"url": "https://x/out.png"}}
        demo_run._download = lambda url, target: (open(target, "wb").write(b"PNG"), 3)[1]
        os.environ["VIBE_API_TOKEN"] = "oc_test_token_not_real"

    def tearDown(self):
        for name, fn in self._orig.items():
            setattr(preflight, name, fn)
        demo_run.RUNS_DIR = self._orig_runs
        os.environ.pop("VIBE_API_TOKEN", None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, argv):
        old = sys.argv
        sys.argv = ["demo_run.py"] + argv
        try:
            demo_run.main()
        finally:
            sys.argv = old
        run_dir = os.path.join(self.tmp, sorted(os.listdir(self.tmp))[0])
        with open(os.path.join(run_dir, "transcript.json"), encoding="utf-8") as f:
            return run_dir, json.load(f)

    def test_dry_run_never_calls_generate(self):
        called = []
        preflight.api_generate = lambda *a, **k: called.append(a) or {}
        run_dir, payload = self._run(["--type", "image", "--model", "z-image"])
        self.assertEqual(called, [], "POST /generate must not fire without --spend")
        self.assertFalse(payload["spent_for_real"])
        self.assertIn("estimate", [s["name"] for s in payload["steps"]])
        self.assertNotIn("generate", [s["name"] for s in payload["steps"]])

    def test_full_run_walks_every_step_and_writes_the_artifact(self):
        run_dir, payload = self._run(["--type", "image", "--model", "z-image", "--spend"])
        names = [s["name"] for s in payload["steps"]]
        self.assertEqual(names, [
            "whoami", "balance_before", "capabilities", "validate_deliberately_wrong",
            "validate_correct", "estimate", "generate", "poll_status", "download", "balance_after",
        ])
        self.assertTrue(os.path.isfile(os.path.join(run_dir, "output.png")))
        self.assertTrue(os.path.isfile(os.path.join(run_dir, "RESULT.md")))

    def test_the_deliberate_mistake_is_caught_before_any_spend(self):
        _, payload = self._run(["--spend"])
        step = next(s for s in payload["steps"] if s["name"] == "validate_deliberately_wrong")
        # ok=True means "the step did its job" -- and this step's job is to
        # reject the request, so finding errors is the success condition.
        self.assertTrue(step["ok"])
        self.assertTrue(step["result"]["errors"])
        # The message must say where the field IS valid -- "unknown field" alone
        # leaves the agent guessing; "that field belongs to type=X" is a fix.
        self.assertIn("type=", " ".join(step["result"]["errors"]))

    def test_price_ceiling_blocks_the_spend(self):
        called = []
        preflight.api_generate = lambda *a, **k: called.append(a) or {}
        preflight.api_estimate = lambda *a, **k: {"estimated_cost_rub": 900}
        _, payload = self._run(["--spend", "--max-price", "50"])
        self.assertEqual(called, [], "an estimate above --max-price must stop the run")

    def test_api_error_is_recorded_not_raised(self):
        preflight.api_estimate = lambda *a, **k: (_ for _ in ()).throw(
            preflight.VibeApiError("HTTP 402: insufficient balance", status=402))
        _, payload = self._run(["--spend"])
        last = payload["steps"][-1]
        self.assertEqual(last["name"], "error")
        self.assertEqual(last["result"]["status"], 402)

    def test_no_credential_ever_reaches_the_transcript(self):
        run_dir, _ = self._run(["--spend"])
        for name in ("transcript.json", "RESULT.md"):
            with open(os.path.join(run_dir, name), encoding="utf-8") as f:
                self.assertNotIn("oc_test_token_not_real", f.read())


if __name__ == "__main__":
    unittest.main()
