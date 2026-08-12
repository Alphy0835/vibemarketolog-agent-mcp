"""
Offline tests for examples/benchmark/run.py.

The benchmark spends real money on both sides (Anthropic tokens to drive the
agent, platform balance in --mode spend), so every structural mistake has to be
caught before it runs. These tests drive the whole harness with a scripted fake
Anthropic client -- no network, no keys, no spend.

The load-bearing property is symmetry: if the two arms differ in anything except
their tool set, the benchmark measures the difference between two prompts rather
than the difference the repo is about. Several tests below exist only to pin
that down.
"""
import importlib.util
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import preflight

_spec = importlib.util.spec_from_file_location(
    "benchmark_run", os.path.join(ROOT, "examples", "benchmark", "run.py"))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

_st_spec = importlib.util.spec_from_file_location(
    "session_tokens", os.path.join(ROOT, "examples", "benchmark", "session_tokens.py"))
sesstok = importlib.util.module_from_spec(_st_spec)
_st_spec.loader.exec_module(sesstok)

FIXTURE = os.path.join(ROOT, "examples", "capabilities.sample.json")


def load_caps():
    with open(FIXTURE, encoding="utf-8") as f:
        return json.load(f)


class _Block:
    def __init__(self, type_, **kw):
        self.type = type_
        for k, v in kw.items():
            setattr(self, k, v)


class _Usage:
    def __init__(self, i, o):
        self.input_tokens = i
        self.output_tokens = o
        self.cache_read_input_tokens = 0
        self.cache_creation_input_tokens = 0


class _Resp:
    def __init__(self, content, stop_reason, usage):
        self.content = content
        self.stop_reason = stop_reason
        self.usage = usage


class FakeClient:
    """Replays a scripted list of responses and records what it was called with."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.script.pop(0)


def tool_turn(name, tool_input, in_tokens=1000, out_tokens=100):
    return _Resp([_Block("tool_use", id="tu_1", name=name, input=tool_input)],
                 "tool_use", _Usage(in_tokens, out_tokens))


def final_turn(text="готово", in_tokens=500, out_tokens=50):
    return _Resp([_Block("text", text=text)], "end_turn", _Usage(in_tokens, out_tokens))


class ArmSymmetryTests(unittest.TestCase):
    """The arms must differ in exactly one dimension."""

    @classmethod
    def setUpClass(cls):
        cls.arms = bench.build_arms(load_caps())

    def test_both_arms_share_the_submit_tool_verbatim(self):
        for arm in self.arms.values():
            submit = [t for t in arm["tools"] if t["name"] == "submit_generation"]
            self.assertEqual(len(submit), 1)
            self.assertIs(submit[0], bench.SUBMIT_TOOL)

    def test_arms_differ_only_in_their_lookup_tools(self):
        names = {a: {t["name"] for t in arm["tools"]} for a, arm in self.arms.items()}
        self.assertEqual(names["naive"] & names["mcp"], {"submit_generation"})

    def test_naive_arm_can_reach_every_fact_the_mcp_arm_can(self):
        """Otherwise this measures 'informed vs uninformed', which proves
        nothing. The naive arm gets the full docs page and the full
        capabilities JSON -- the two sources the MCP tools are built from."""
        naive = {t["name"] for t in self.arms["naive"]["tools"]}
        self.assertIn("read_docs_page", naive)
        self.assertIn("get_capabilities", naive)

    def test_every_tool_is_shaped_the_way_the_messages_api_wants(self):
        """Caught a real 400 the hard way: tools/mcp_server.py spells it
        `inputSchema` (MCP), the Messages API wants `input_schema`. The naive
        arm hand-writes its tools and was fine; the mcp arm forwarded the
        server's own and died on its first call -- half a benchmark. A
        name-only check missed it, so this one asserts the shape."""
        for arm_name, arm in self.arms.items():
            for tool in arm["tools"]:
                self.assertIn("input_schema", tool, f"{arm_name}/{tool['name']}")
                self.assertNotIn("inputSchema", tool, f"{arm_name}/{tool['name']}")
                self.assertEqual(tool["input_schema"].get("type"), "object",
                                 f"{arm_name}/{tool['name']}")

    def test_naive_docs_tool_returns_the_whole_corpus(self):
        text = self.arms["naive"]["handlers"]["read_docs_page"]({})
        self.assertGreater(len(text), 50_000)
        self.assertIn("image_input", text)

    def test_mcp_handlers_cover_every_mcp_tool(self):
        arm = self.arms["mcp"]
        advertised = {t["name"] for t in arm["tools"]} - {"submit_generation"}
        self.assertEqual(advertised, set(arm["handlers"]))


class BriefTests(unittest.TestCase):
    def test_brief_gives_away_nothing_about_the_tool_sets(self):
        """A brief that hints at one arm's tools rigs the result."""
        with open(os.path.join(ROOT, "examples", "benchmark", "BRIEF.md"), encoding="utf-8") as f:
            brief = f.read()
        body = brief.split("-->", 1)[-1].lower()
        for leak in ["search_docs", "check_request", "describe_model", "mcp",
                     "read_docs_page", "get_capabilities", "image_input"]:
            self.assertNotIn(leak, body, f"brief mentions {leak}")


class JudgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.caps = load_caps()

    def test_valid_video_request_scores_clean(self):
        v = bench.judge(self.caps, {
            "type": "video", "model": "minimax-h3",
            "params": {"prompt": "чашка кофе", "aspect_ratio": "9:16"},
        })
        self.assertTrue(v["valid"])
        self.assertEqual(v["wasted_rub"], 0)

    def test_the_documented_mistake_is_scored_as_wasted_money(self):
        """z-image, not a video model: the money figure may only be asserted
        on a model whose published price is flat. Every video model in the
        catalog bills by the second, so 'you wasted N RUB' there would be a
        guess dressed as a measurement."""
        v = bench.judge(self.caps, {
            "type": "image", "model": "z-image",
            "params": {"prompt": "чашка кофе", "video_duration": 5},
        })
        self.assertFalse(v["valid"])
        self.assertTrue(v["catalog_price_is_exact"])
        self.assertGreater(v["wasted_rub"], 0)
        self.assertTrue(any("video_duration" in e for e in v["errors"]))

    def test_the_documented_image_input_mistake_is_still_caught(self):
        """Separated from the money assertion above: catching the mistake and
        pricing it are different claims, and only one of them is flat-priced."""
        v = bench.judge(self.caps, {
            "type": "video", "model": "minimax-h3",
            "params": {"prompt": "чашка кофе", "image_input": "https://x/1.jpg"},
        })
        self.assertFalse(v["valid"])
        self.assertTrue(any("image_input" in e for e in v["errors"]))

    def test_no_submission_is_a_failure_not_a_crash(self):
        v = bench.judge(self.caps, None)
        self.assertFalse(v["submitted"])
        self.assertFalse(v["valid"])

    def test_per_second_model_reports_its_formula_instead_of_a_made_up_price(self):
        rub, note, exact = bench.price_of(self.caps, "video", "motion-control-720p", {})
        self.assertIsNone(rub)
        self.assertFalse(exact)
        self.assertIn("video_duration", note)

    def test_variable_price_model_is_not_reported_as_exact(self):
        """The bug this catches cost the benchmark its credibility once:
        pixverse-v6 publishes price=40 (default parameters) next to
        '1080p with audio 19 RUB/s'. Quoting 40 against a 5-second 1080p
        request marked four correct agent estimates as wrong."""
        spec = self.caps["models"]["video"]["pixverse-v6"]
        self.assertIsNotNone(spec.get("price_from"),
                             "fixture predates price_from -- refresh it, or this test proves nothing")
        self.assertNotEqual(spec["price_from"], spec.get("price"))
        rub, note, exact = bench.price_of(self.caps, "video", "pixverse-v6", {
            "prompt": "x", "duration": 5, "resolution": "1080p", "generate_audio": True,
        })
        self.assertFalse(exact, "a per-second price must not be reported as exact")
        self.assertIsNotNone(note)

    def test_no_money_is_called_wasted_when_the_price_is_not_known_exactly(self):
        """'Wasted N RUB' is the loudest number in the report. It may only be
        claimed when N actually applies to the submitted request."""
        v = bench.judge(self.caps, {
            "type": "video", "model": "pixverse-v6",
            "params": {"prompt": "x", "duration": 5, "resolution": "1080p",
                       "image_input": "https://x/1.jpg"},
        })
        self.assertFalse(v["valid"])
        self.assertEqual(v["wasted_rub"], 0)
        self.assertFalse(v["catalog_price_is_exact"])


class SubmitHandlerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.caps = load_caps()

    def _state(self, mode, max_spend=200.0):
        state = {"submission": None, "log": []}
        state["submit"] = bench.submit_handler(mode, self.caps, "oc_test", max_spend, state)
        return state

    def test_simulate_accepts_an_invalid_body_exactly_like_the_platform(self):
        """A validating stub would leak the answer back to the agent and destroy
        the measurement. The platform accepts these; so must the stub."""
        state = self._state("simulate")
        out = state["submit"]({"type": "video", "model": "minimax-h3",
                               "params": {"prompt": "x", "image_input": "https://x/1.jpg"}})
        self.assertNotIn("error", out)
        self.assertEqual(out["status"], "processing")

    def test_simulate_never_touches_the_platform(self):
        called = []
        originals = {n: getattr(preflight, n) for n in ("api_generate", "api_estimate")}
        for name in originals:
            setattr(preflight, name, lambda *a, _n=name, **k: called.append(_n))
        try:
            state = self._state("simulate")
            state["submit"]({"type": "image", "model": "z-image", "params": {"prompt": "x"}})
        finally:
            # Restore: these are module-level functions, and leaving a stub in
            # place leaks into every later test in the same process.
            for name, fn in originals.items():
                setattr(preflight, name, fn)
        self.assertEqual(called, [])

    def test_the_submission_is_recorded_for_scoring(self):
        state = self._state("simulate")
        state["submit"]({"type": "image", "model": "z-image",
                         "params": {"prompt": "x"}, "expected_cost_rub": 1.2})
        self.assertEqual(state["submission"]["model"], "z-image")
        self.assertEqual(state["submission"]["expected_cost_rub"], 1.2)

    def test_spend_mode_refuses_a_generation_over_the_ceiling(self):
        called = []
        orig = preflight.api_generate
        preflight.api_generate = lambda *a, **k: called.append(a) or {}
        try:
            state = self._state("spend", max_spend=50.0)
            out = state["submit"]({"type": "video", "model": "minimax-h3", "params": {"prompt": "x"}})
        finally:
            preflight.api_generate = orig
        self.assertIn("error", out)
        self.assertEqual(called, [], "the ceiling must stop the call, not report it afterwards")

    def test_api_failure_is_returned_as_content_not_raised(self):
        orig = preflight.api_generate
        preflight.api_generate = lambda *a, **k: (_ for _ in ()).throw(
            preflight.VibeApiError("HTTP 402", status=402))
        try:
            state = self._state("spend")
            out = state["submit"]({"type": "image", "model": "z-image", "params": {"prompt": "x"}})
        finally:
            preflight.api_generate = orig
        self.assertEqual(out["status"], 402)


class AgentLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.caps = load_caps()
        cls.arms = bench.build_arms(cls.caps)

    def _run(self, arm_name, script, mode="simulate"):
        state = {"submission": None, "log": []}
        state["submit"] = bench.submit_handler(mode, self.caps, None, 200.0, state)
        client = FakeClient(script)
        result = bench.run_arm(client, arm_name, self.arms[arm_name], "brief", "medium", 20, state)
        return client, state, result

    def test_tokens_are_summed_across_every_turn(self):
        _, _, r = self._run("mcp", [
            tool_turn("search_docs", {"query": "видео"}, 1000, 100),
            tool_turn("describe_model", {"type": "video", "model": "minimax-h3"}, 2000, 200),
            final_turn(in_tokens=3000, out_tokens=300),
        ])
        self.assertEqual(r["tokens"]["input"], 6000)
        self.assertEqual(r["tokens"]["output"], 600)
        self.assertEqual(r["total_tokens"], 6600)
        self.assertEqual(r["turns"], 3)

    def test_tool_calls_are_counted_by_name(self):
        _, _, r = self._run("mcp", [
            tool_turn("search_docs", {"query": "a"}),
            tool_turn("search_docs", {"query": "b"}),
            final_turn(),
        ])
        self.assertEqual(r["tool_calls"], {"search_docs": 2})

    def test_both_arms_get_the_same_system_prompt_model_and_effort(self):
        c1, _, _ = self._run("naive", [final_turn()])
        c2, _, _ = self._run("mcp", [final_turn()])
        for key in ("system", "model", "output_config", "max_tokens"):
            self.assertEqual(c1.calls[0][key], c2.calls[0][key], key)

    def test_a_broken_handler_does_not_abort_the_run(self):
        arm = self.arms["mcp"]
        orig = arm["handlers"]["search_docs"]
        arm["handlers"]["search_docs"] = lambda a: (_ for _ in ()).throw(RuntimeError("boom"))
        try:
            _, _, r = self._run("mcp", [tool_turn("search_docs", {"query": "x"}), final_turn()])
        finally:
            arm["handlers"]["search_docs"] = orig
        self.assertEqual(r["turns"], 2)

    def test_max_turns_bounds_a_looping_agent(self):
        script = [tool_turn("search_docs", {"query": "x"}) for _ in range(50)]
        state = {"submission": None, "log": []}
        state["submit"] = bench.submit_handler("simulate", self.caps, None, 200.0, state)
        r = bench.run_arm(FakeClient(script), "mcp", self.arms["mcp"], "brief", "medium", 4, state)
        self.assertEqual(r["turns"], 4)

    def test_end_to_end_produces_a_scored_verdict(self):
        _, state, r = self._run("naive", [
            tool_turn("read_docs_page", {}),
            tool_turn("submit_generation", {
                "type": "video", "model": "minimax-h3",
                "params": {"prompt": "чашка кофе", "image_input": "https://x/1.jpg"},
                "expected_cost_rub": 222,
            }),
            final_turn(),
        ])
        verdict = bench.judge(self.caps, state["submission"])
        self.assertFalse(verdict["valid"])
        self.assertTrue(any("image_input" in e for e in verdict["errors"]))
        self.assertEqual(r["tool_calls"]["submit_generation"], 1)


class RejudgeDisclosureTests(unittest.TestCase):
    """A re-scored run must say so in the file people read.

    raw.json already carried `rejudged: true`, but RESULTS.md did not, so a
    reader of the report alone would think the verdicts came straight out of
    the run. Recomputing a verdict after the fact is legitimate -- hiding that
    you did is not."""

    def _payload(self, **extra):
        p = {
            "started": "2026-08-12-000000", "mode": "simulate",
            "model": "claude-opus-5", "effort": "medium",
            "runs": [
                {"arm": "mcp", "run": 1, "turns": 4, "seconds": 30, "usd": 0.05,
                 "tokens": {"input": 7000, "output": 800, "cache_read": 0, "cache_write": 0},
                 "total_tokens": 7800, "tool_calls": {"search_docs": 1},
                 "verdict": {"submitted": True, "valid": True, "errors": [],
                             "type": "video", "model": "minimax-h3",
                             "catalog_price_rub": 222, "catalog_price_is_exact": True,
                             "price_note": None, "expected_cost_rub": 222, "wasted_rub": 0}},
            ],
        }
        p.update(extra)
        return p

    def _render(self, payload):
        d = tempfile.mkdtemp()
        bench.write_results_md(d, payload)
        path = os.path.join(d, "RESULTS.md")
        with open(path, encoding="utf-8") as f:
            body = f.read()
        os.unlink(path)
        os.rmdir(d)
        return body

    def test_a_rejudged_run_says_so_in_results_md(self):
        body = self._render(self._payload(rejudged=True, rejudge_note="Вердикты пересчитаны офлайн."))
        self.assertIn("пересчитаны", body)

    def test_a_normal_run_carries_no_such_warning(self):
        body = self._render(self._payload())
        self.assertNotIn("пересчитаны", body)

    def test_the_published_run_is_marked_as_rejudged(self):
        """The committed run really was re-scored after the validator fix, so
        its report has to carry the notice -- this pins the actual artifact,
        not just the renderer."""
        run_dir = os.path.join(ROOT, "examples", "benchmark", "runs")
        raws = [os.path.join(run_dir, d, "raw.json") for d in os.listdir(run_dir)
                if os.path.isdir(os.path.join(run_dir, d))]
        for raw in raws:
            with open(raw, encoding="utf-8") as f:
                payload = json.load(f)
            if not payload.get("rejudged"):
                continue
            with open(os.path.join(os.path.dirname(raw), "RESULTS.md"), encoding="utf-8") as f:
                self.assertIn("пересчитаны", f.read(), f"{raw} is rejudged but its report is silent")


class SessionTranscriptTests(unittest.TestCase):
    """session_tokens.py reads Claude Code transcripts for the subscription
    run (SUBSCRIPTION.md). It reports numbers that will be published, so the
    arithmetic gets pinned down here rather than trusted."""

    LINES = [
        {"type": "assistant", "message": {
            "model": "claude-opus-5",
            "usage": {"input_tokens": 10, "cache_creation_input_tokens": 1000,
                      "cache_read_input_tokens": 5000, "output_tokens": 200},
            "content": [{"type": "tool_use", "name": "search_docs"},
                        {"type": "text", "text": "..."}]}},
        {"type": "assistant", "message": {
            "model": "claude-opus-5",
            "usage": {"input_tokens": 5, "cache_creation_input_tokens": 0,
                      "cache_read_input_tokens": 6000, "output_tokens": 100},
            "content": [{"type": "tool_use", "name": "search_docs"}]}},
        {"type": "user", "message": {"content": "no usage here"}},
    ]

    def _write(self, lines, extra=""):
        fd, path = tempfile.mkstemp(suffix=".jsonl")
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            for rec in lines:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.write(extra)
        self.addCleanup(os.unlink, path)
        return path

    def test_sums_usage_and_counts_tools(self):
        s = sesstok.read_session(self._write(self.LINES))
        self.assertEqual(s["turns"], 2)          # the user line has no usage
        self.assertEqual(s["input"], 15)
        self.assertEqual(s["cache_creation"], 1000)
        self.assertEqual(s["cache_read"], 11000)
        self.assertEqual(s["output"], 300)
        self.assertEqual(s["tools"], {"search_docs": 2})
        self.assertEqual(s["model"], "claude-opus-5")

    def test_context_counts_every_token_the_model_processed(self):
        s = sesstok.read_session(self._write(self.LINES))
        self.assertEqual(s["context"], 15 + 1000 + 11000)

    def test_billable_discounts_cache_reads(self):
        """Reporting context as if it were all billed would overstate the cost
        of the arm that loads a big page once and then re-reads it cached --
        which is the naive arm. Overstating against yourself is still wrong."""
        s = sesstok.read_session(self._write(self.LINES))
        self.assertEqual(s["billable"], round(15 + 1000 + 11000 / 10))
        self.assertLess(s["billable"], s["context"])

    def test_a_half_written_last_line_does_not_crash_it(self):
        """A live session is appended to while you read it."""
        s = sesstok.read_session(self._write(self.LINES, extra='{"type": "assis'))
        self.assertEqual(s["turns"], 2)

    def test_output_tokens_are_not_counted_as_context(self):
        s = sesstok.read_session(self._write(self.LINES))
        self.assertNotIn(s["output"], (s["context"] - (15 + 1000 + 11000),))
        self.assertEqual(s["context"], 12015)


class LongBriefTests(unittest.TestCase):
    def test_long_brief_gives_away_nothing_about_the_tool_sets(self):
        """Same rule as the short brief: the arms differ in tools, so the
        brief must not name any."""
        with open(os.path.join(ROOT, "examples", "benchmark", "LONG_BRIEF.md"),
                  encoding="utf-8") as f:
            body = f.read().split("-->")[-1]
        for leak in ["search_docs", "fetch_doc", "check_request", "describe_model",
                     "find_endpoint", "list_sections", "read_docs_page",
                     "get_capabilities", "llms-full", "grep", "MCP", "mcp"]:
            self.assertNotIn(leak, body, f"long brief mentions {leak}")

    def test_long_brief_spans_several_type_schemas(self):
        """The point of the long brief is that one docs page has to survive
        many turns and several schemas; if it collapsed to one type it would
        just be the short brief again."""
        with open(os.path.join(ROOT, "examples", "benchmark", "LONG_BRIEF.md"),
                  encoding="utf-8") as f:
            body = f.read().lower()
        for need in ["логотип", "ролик", "озвучк", "музык", "текст"]:
            self.assertIn(need, body)


class ReportTests(unittest.TestCase):
    def test_results_md_renders_both_arms_and_the_ratio(self):
        payload = {
            "started": "2026-08-12-000000", "mode": "simulate",
            "model": "claude-opus-5", "effort": "medium",
            "runs": [
                {"arm": "naive", "run": 1, "turns": 3, "seconds": 40, "usd": 0.4,
                 "tokens": {"input": 60000, "output": 900, "cache_read": 0, "cache_write": 0},
                 "total_tokens": 60900, "tool_calls": {"read_docs_page": 1},
                 "verdict": {"submitted": True, "valid": False, "errors": ["field 'image_input' ..."],
                             "type": "video", "model": "minimax-h3", "catalog_price_rub": 222,
                             "catalog_price_is_exact": True, "price_note": None,"expected_cost_rub": 222, "wasted_rub": 222}},
                {"arm": "mcp", "run": 1, "turns": 4, "seconds": 30, "usd": 0.05,
                 "tokens": {"input": 7000, "output": 800, "cache_read": 0, "cache_write": 0},
                 "total_tokens": 7800, "tool_calls": {"search_docs": 1},
                 "verdict": {"submitted": True, "valid": True, "errors": [],
                             "type": "video", "model": "minimax-h3", "catalog_price_rub": 222,
                             "catalog_price_is_exact": True, "price_note": None,"expected_cost_rub": 222, "wasted_rub": 0}},
            ],
        }
        tmp = tempfile.mkdtemp()
        bench.write_results_md(tmp, payload)
        with open(os.path.join(tmp, "RESULTS.md"), encoding="utf-8") as f:
            md = f.read()
        self.assertIn("naive", md)
        self.assertIn("mcp", md)
        self.assertIn("7.8×", md)          # 60900 / 7800
        self.assertIn("222", md)           # wasted RUB surfaced
        self.assertIn("image_input", md)   # the actual error is shown, not just a count


if __name__ == "__main__":
    unittest.main()
