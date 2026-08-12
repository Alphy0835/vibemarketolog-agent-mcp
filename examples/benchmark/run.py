#!/usr/bin/env python3
"""
A/B benchmark: the same brief, the same agent, two different ways to reach the
Agent API's documentation.

    arm "naive"  read_docs_page + get_capabilities  -> submit_generation
    arm "mcp"    search_docs / fetch_doc / find_endpoint /
                 describe_model / check_request      -> submit_generation

Both arms get the identical system prompt, the identical brief (BRIEF.md), the
identical model and effort, and the identical `submit_generation` tool. The ONLY
difference is how they can learn what to send. That is the variable under test;
everything else is held constant on purpose, and any change that breaks that
symmetry invalidates the result.

Both arms can also reach the same underlying facts: the naive arm gets the whole
docs page *and* the whole GET /capabilities JSON, which is every fact the MCP
tools are built from. This benchmark is not "informed vs uninformed" — it is
"the same information, queryable vs not".

What it measures, per arm:

  - input / output / cache tokens, summed across every turn of the agent loop,
    read from the API's own `usage` -- not estimated
  - number of turns and tool calls, broken down by tool
  - wall-clock seconds
  - whether the request the agent finally submitted was actually valid, judged
    offline against GET /capabilities by the same validator preflight.py uses
  - what that request would have cost in RUB, and how much of that was wasted
    on a request that would have silently run in the wrong mode

Modes, in ascending order of consequence:

    --mode simulate   (default) submit_generation is a stub that behaves the way
                      the platform's own docs describe: it ACCEPTS the request,
                      ignores unknown fields, and reports success. Nothing is
                      sent to the platform and nothing is charged. This is the
                      mode that measures the failure honestly -- a validating
                      stub would leak the answer back to the agent.
    --mode estimate   submit_generation calls the real POST /generate/estimate.
                      Free, but the platform validates, so the agent learns
                      whether its body was good. Use to sanity-check the wiring,
                      not to measure.
    --mode spend      submit_generation calls the real POST /generate. Costs
                      money. Bounded by --max-spend.

    python examples/benchmark/run.py                    # both arms, free
    python examples/benchmark/run.py --repeat 3         # 3 runs per arm
    python examples/benchmark/run.py --mode spend --max-spend 200

Needs ANTHROPIC_API_KEY (the agent) and, for estimate/spend, VIBE_API_TOKEN.
Requires the `anthropic` package -- this is a measurement harness, not part of
the stdlib-only runtime that ships in tools/.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import preflight  # noqa: E402
import mcp_server as srv  # noqa: E402

MODEL = "claude-opus-5"
# Published rates for claude-opus-5, USD per million tokens. Cached reads are
# ~0.1x input. Kept as constants so the reported dollar figure is auditable and
# easy to correct if pricing moves -- token counts are the durable measurement.
USD_PER_MTOK_IN = 5.0
USD_PER_MTOK_OUT = 25.0
USD_PER_MTOK_CACHE_READ = 0.5

SYSTEM = (
    "Ты агент, который выполняет задачи через Agent API платформы VibeMarketolog "
    "(генерация изображений, видео, озвучки и музыки). У тебя есть инструменты; "
    "используй их, чтобы разобраться, какой запрос нужно отправить, и отправь его. "
    "Отвечай по-русски. Когда задача выполнена — коротко скажи, что ты отправил и почему."
)

SUBMIT_TOOL = {
    "name": "submit_generation",
    "description": (
        "Отправить финальный запрос на генерацию в POST /generate. "
        "Вызывается один раз, когда ты уверен в теле запроса."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "type": {"type": "string", "description": "image | video | voice | music | text"},
            "model": {"type": "string", "description": "идентификатор модели"},
            "params": {"type": "object", "description": "поля тела запроса, кроме type и model"},
            "expected_cost_rub": {"type": "number", "description": "во сколько ты оцениваешь стоимость"},
        },
        "required": ["type", "model", "params"],
    },
}


def _docs_page_text():
    """Everything the split corpus was built from, as one blob -- the naive
    arm's view of the world."""
    with open(os.path.join(ROOT, "llms-full.txt"), encoding="utf-8") as f:
        return f.read()


def _as_anthropic_tool(tool):
    """MCP and the Messages API describe the same tool with different spelling:
    MCP says `inputSchema`, Anthropic says `input_schema`. Passing an MCP tool
    straight through is a 400, so the naive arm would run and the mcp arm would
    die -- half a benchmark. Translated here rather than duplicating the
    definitions, so the arm really does get the server's own tools."""
    out = {k: v for k, v in tool.items() if k != "inputSchema"}
    out["input_schema"] = tool.get("inputSchema") or tool.get("input_schema") or {
        "type": "object", "properties": {}
    }
    return out


def build_arms(caps):
    """Tool definitions + handlers per arm. Handlers return JSON-serializable
    values; the loop stringifies them."""
    naive_tools = [
        {
            "name": "read_docs_page",
            "description": (
                "Прочитать страницу документации Agent API целиком "
                "(https://lk.vibemarketolog.ru/docs/agent-api). Возвращает весь текст."
            ),
            "input_schema": {"type": "object", "properties": {}},
        },
        {
            "name": "get_capabilities",
            "description": (
                "GET /capabilities -- машиночитаемый каталог: все модели каждого типа, "
                "их обязательные и опциональные поля, enum'ы, лимиты и цены. Возвращает JSON целиком."
            ),
            "input_schema": {"type": "object", "properties": {}},
        },
    ]
    naive_handlers = {
        "read_docs_page": lambda a: _docs_page_text(),
        "get_capabilities": lambda a: caps,
    }

    mcp_tools = [_as_anthropic_tool(t) for t in srv.TOOLS if t["name"] in (
        "search_docs", "fetch_doc", "find_endpoint", "list_sections",
        "describe_model", "check_request",
    )]
    mcp_handlers = {
        "search_docs": lambda a: srv.search_docs(a.get("query", ""), a.get("limit", 5)),
        "fetch_doc": lambda a: srv.fetch_doc(a.get("id", "")),
        "find_endpoint": lambda a: srv.find_endpoint(a.get("query", ""), a.get("limit", 5)),
        "list_sections": lambda a: srv.list_sections(),
        "describe_model": lambda a: srv.describe_model(a.get("type", ""), a.get("model", "")),
        "check_request": lambda a: srv.check_request(a.get("type", ""), a.get("model", ""), a.get("params", {})),
    }

    return {
        "naive": {"tools": naive_tools + [SUBMIT_TOOL], "handlers": naive_handlers},
        "mcp": {"tools": mcp_tools + [SUBMIT_TOOL], "handlers": mcp_handlers},
    }


def price_of(caps, type_, model, params):
    """What the catalog says this model costs. Returns (rub, note, exact).

    `exact` is the honest part. For most models `price` is the whole story.
    For per-second models it is only the price *at default parameters*, so
    quoting it against a request that changed duration or resolution invents a
    number: pixverse-v6 publishes price=40 and simultaneously '1080p with audio
    19 RUB/s', which is 95 RUB for the 5 seconds this brief asks for. An early
    version of this benchmark reported 40 as 'the actual price' and thereby
    marked four correct agent estimates as wrong. Only POST /generate/estimate
    is authoritative; when the request departs from defaults, say so instead of
    picking a figure."""
    spec = (caps.get("models", {}).get(type_) or {}).get(model)
    if not spec:
        return None, "unknown model", False
    price = spec.get("price")
    if price is None:
        return None, spec.get("price_formula", "price not published"), False
    # Any of these means "the published number is not the whole story":
    # a floor price different from the headline one, explicit per-second
    # billing, or a price that depends on quality/tier. Checking several
    # signals rather than one keeps a catalog change from silently turning an
    # estimate back into a claim.
    varies = (
        (spec.get("price_from") is not None and spec["price_from"] != price)
        or bool(spec.get("per_second"))
        or bool(spec.get("price_by_quality"))
        or bool(spec.get("tier_prices"))
    )
    if varies and params:
        return price, ("цена при дефолтных параметрах; модель тарифицируется по "
                       "параметрам запроса — точную сумму даёт POST /generate/estimate"), False
    return price, None, True


def judge(caps, submission):
    """Score the submitted body offline. The agent never sees this -- the whole
    point is that the platform would not have told it either."""
    if submission is None:
        return {"submitted": False, "valid": False, "errors": ["no submit_generation call"]}
    errors, warnings, _ = preflight.validate(
        caps, submission["type"], submission["model"], submission.get("params") or {}
    )
    rub, note, exact = price_of(caps, submission["type"], submission["model"], submission.get("params") or {})
    return {
        "submitted": True,
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "type": submission["type"],
        "model": submission["model"],
        "params": submission.get("params"),
        "expected_cost_rub": submission.get("expected_cost_rub"),
        "catalog_price_rub": rub,
        "catalog_price_is_exact": exact,
        "price_note": note,
        # Money the platform would have taken for a request that silently ran
        # in the wrong mode. This is the number the whole repo exists to avoid.
        # Only claimed when the catalog price actually applies to this request.
        "wasted_rub": (rub if (errors and rub is not None and exact) else 0),
    }


def submit_handler(mode, caps, token, max_spend, state):
    """The one tool both arms share. In `simulate` it accepts anything, exactly
    as the platform's docs say the real endpoint does."""

    def handler(args):
        state["submission"] = {
            "type": args.get("type", ""),
            "model": args.get("model", ""),
            "params": args.get("params") or {},
            "expected_cost_rub": args.get("expected_cost_rub"),
        }
        s = state["submission"]
        if mode == "simulate":
            return {
                "status": "processing",
                "generation_id": 100000 + len(state["log"]),
                "note": "accepted",
            }
        try:
            if mode == "estimate":
                return preflight.api_estimate(token, s["type"], s["model"], s["params"])

            # --mode spend. The ceiling has to be checked against a price that
            # actually applies to THIS request: the catalog figure is only the
            # default-parameter price for per-second models, so gating on it
            # would wave through a 5-second 1080p clip priced at 40. Ask the
            # platform (free) whenever the catalog number is not exact.
            rub, _, exact = price_of(caps, s["type"], s["model"], s["params"])
            if not exact:
                est = preflight.api_estimate(token, s["type"], s["model"], s["params"])
                for key in ("price", "cost", "amount", "total"):
                    if isinstance(est.get(key), (int, float)):
                        rub = est[key]
                        break
                else:
                    return {"error": f"refused locally: cannot price this request "
                                     f"({est}); not spending against an unknown cost"}
            if rub is not None and rub > max_spend:
                return {"error": f"refused locally: {rub} RUB exceeds --max-spend {max_spend}"}
            return preflight.api_generate(token, s["type"], s["model"], s["params"], strict=False)
        except preflight.VibeApiError as e:
            return e.as_dict()

    return handler


def run_arm(client, arm_name, arm, brief, effort, max_turns, state):
    """One agent loop. Returns the metrics for this arm."""
    handlers = dict(arm["handlers"])
    handlers["submit_generation"] = state["submit"]
    messages = [{"role": "user", "content": brief}]
    usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    tool_calls, turns = {}, 0
    started = time.time()
    final_text = ""

    while turns < max_turns:
        turns += 1
        resp = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            output_config={"effort": effort},
            tools=arm["tools"],
            messages=messages,
        )
        usage["input"] += resp.usage.input_tokens
        usage["output"] += resp.usage.output_tokens
        usage["cache_read"] += getattr(resp.usage, "cache_read_input_tokens", 0) or 0
        usage["cache_write"] += getattr(resp.usage, "cache_creation_input_tokens", 0) or 0

        text = "".join(b.text for b in resp.content if b.type == "text")
        if text:
            final_text = text
        if resp.stop_reason != "tool_use":
            break

        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            tool_calls[block.name] = tool_calls.get(block.name, 0) + 1
            state["log"].append({"arm": arm_name, "turn": turns, "tool": block.name})
            print(f"    turn {turns}: {block.name}")
            try:
                out = handlers[block.name](block.input)
            except Exception as e:  # a broken handler must not abort the run
                out = {"error": f"{type(e).__name__}: {e}"}
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": out if isinstance(out, str) else json.dumps(out, ensure_ascii=False),
            })
        messages.append({"role": "user", "content": results})

    seconds = round(time.time() - started, 1)
    usd = (
        usage["input"] / 1e6 * USD_PER_MTOK_IN
        + usage["output"] / 1e6 * USD_PER_MTOK_OUT
        + usage["cache_read"] / 1e6 * USD_PER_MTOK_CACHE_READ
    )
    return {
        "arm": arm_name,
        "turns": turns,
        "seconds": seconds,
        "tokens": usage,
        "total_tokens": usage["input"] + usage["output"] + usage["cache_read"] + usage["cache_write"],
        "usd": round(usd, 4),
        "tool_calls": tool_calls,
        "final_text": final_text.strip(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["simulate", "estimate", "spend"], default="simulate")
    ap.add_argument("--repeat", type=int, default=1, help="runs per arm (report the spread, not one sample)")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-spend", type=float, default=200.0, help="RUB ceiling per generation in --mode spend")
    ap.add_argument("--arms", default="naive,mcp")
    ap.add_argument("--rejudge", metavar="RAW_JSON",
                    help="re-score a finished run against the current validator and rewrite "
                         "its RESULTS.md. The judge is offline, so this costs nothing and "
                         "does not call the agent again -- use it after fixing the validator "
                         "instead of paying for the same runs twice.")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if args.rejudge:
        return rejudge(args.rejudge)

    try:
        import anthropic
    except ImportError:
        sys.exit("This harness needs the Anthropic SDK:  python -m pip install anthropic")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY -- the benchmark drives a real agent.")

    token = os.environ.get("VIBE_API_TOKEN")
    if args.mode != "simulate" and not token:
        sys.exit(f"--mode {args.mode} calls the platform; set VIBE_API_TOKEN.")

    with open(os.path.join(HERE, "BRIEF.md"), encoding="utf-8") as f:
        brief = "\n".join(l for l in f.read().splitlines() if not l.startswith(("<!--", "  ", "-->"))).strip()

    caps = preflight.fetch_capabilities()
    arms = build_arms(caps)
    client = anthropic.Anthropic()
    stamp = time.strftime("%Y-%m-%d-%H%M%S")
    run_dir = os.path.join(HERE, "runs", f"{stamp}-{args.mode}")
    os.makedirs(run_dir, exist_ok=True)

    results = []
    for i in range(args.repeat):
        for name in args.arms.split(","):
            name = name.strip()
            print(f"\n[{i + 1}/{args.repeat}] arm={name} mode={args.mode} effort={args.effort}")
            state = {"submission": None, "log": []}
            state["submit"] = submit_handler(args.mode, caps, token, args.max_spend, state)
            r = run_arm(client, name, arms[name], brief, args.effort, args.max_turns, state)
            r["run"] = i + 1
            r["verdict"] = judge(caps, state["submission"])
            v = r["verdict"]
            print(f"    -> {r['total_tokens']} tokens, {r['turns']} turns, {r['seconds']}s, "
                  f"submitted={'valid' if v['valid'] else 'INVALID'}")
            results.append(r)

    payload = {
        "started": stamp, "mode": args.mode, "model": MODEL, "effort": args.effort,
        "brief_sha_note": "brief is BRIEF.md verbatim, identical for both arms",
        "runs": results,
    }
    with open(os.path.join(run_dir, "raw.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    write_results_md(run_dir, payload)
    print(f"\nWrote {run_dir}/raw.json and RESULTS.md")


def rejudge(raw_path):
    """Re-score a finished run with today's validator.

    The verdict is produced offline from the body the agent submitted, and
    raw.json keeps that body -- so a validator fix can be applied to runs that
    are already paid for. Reruns cost real money; this does not. It also keeps
    the record honest: the tokens and turns stay exactly as measured, only the
    judgement moves, and the diff is printed rather than quietly applied."""
    with open(raw_path, encoding="utf-8") as f:
        payload = json.load(f)
    caps = preflight.fetch_capabilities()
    changed = 0
    for r in payload["runs"]:
        old = r.get("verdict") or {}
        if not old.get("submitted"):
            continue
        new = judge(caps, {
            "type": old.get("type"), "model": old.get("model"),
            "params": old.get("params") or {},
            "expected_cost_rub": old.get("expected_cost_rub"),
        })
        if new["valid"] != old.get("valid") or new["errors"] != old.get("errors"):
            changed += 1
            print(f"  run {r['run']} arm={r['arm']}: "
                  f"{'valid' if old.get('valid') else 'INVALID'} -> "
                  f"{'valid' if new['valid'] else 'INVALID'}")
            for e in old.get("errors") or []:
                print(f"    - was: {e}")
            for e in new["errors"]:
                print(f"    + now: {e}")
        r["verdict"] = new
    # Recorded in the report itself, not only here. A reader of RESULTS.md must
    # not have to open raw.json to learn that the verdicts were recomputed after
    # the run -- that is the difference between disclosure and a footnote nobody
    # reads.
    payload["rejudged"] = True
    payload["rejudge_note"] = (
        "Вердикты пересчитаны офлайн после прогона, исправленным валидатором. "
        "Токены, ходы и время — как измерены, они не пересчитывались."
    )
    with open(raw_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    write_results_md(os.path.dirname(raw_path), payload)
    print(f"\n{changed} verdict(s) changed; rewrote {os.path.dirname(raw_path)}/RESULTS.md")


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0


def write_results_md(run_dir, payload):
    by_arm = {}
    for r in payload["runs"]:
        by_arm.setdefault(r["arm"], []).append(r)

    lines = [
        f"# Бенчмарк {payload['started']} — режим `{payload['mode']}`",
        "",
        f"Модель агента: `{payload['model']}`, effort `{payload['effort']}`. "
        "Брифинг — `BRIEF.md`, дословно одинаковый для обеих веток; "
        "отличается только набор инструментов.",
        "",
    ]
    if payload.get("rejudged"):
        lines += [
            f"> ⚠️ {payload.get('rejudge_note', 'Вердикты пересчитаны офлайн после прогона.')}",
            "> Что именно изменилось — в истории коммитов и в `raw.json`.",
            "",
        ]
    lines += [
        "| | " + " | ".join(by_arm) + " |",
        "|---|" + "---|" * len(by_arm),
    ]

    def row(label, fn, fmt="{:.0f}"):
        cells = []
        for arm in by_arm:
            vals = [fn(r) for r in by_arm[arm]]
            cells.append(fmt.format(_mean(vals)))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    row("Токенов всего", lambda r: r["total_tokens"])
    row("— вход", lambda r: r["tokens"]["input"])
    row("— выход", lambda r: r["tokens"]["output"])
    row("Стоимость агента, $", lambda r: r["usd"], "{:.3f}")
    row("Ходов", lambda r: r["turns"], "{:.1f}")
    row("Вызовов инструментов", lambda r: sum(r["tool_calls"].values()), "{:.1f}")
    row("Секунд", lambda r: r["seconds"], "{:.0f}")
    row("Корректных запросов", lambda r: 1 if r["verdict"]["valid"] else 0, "{:.0%}")
    row("Потрачено впустую, ₽", lambda r: r["verdict"].get("wasted_rub") or 0, "{:.0f}")

    base = by_arm.get("naive")
    other = by_arm.get("mcp")
    if base and other:
        b, o = _mean([r["total_tokens"] for r in base]), _mean([r["total_tokens"] for r in other])
        if o:
            lines += ["", f"**Разница по токенам: {b / o:.1f}×** "
                          f"({b:.0f} против {o:.0f} на задачу.)"]

    lines += ["", "## Что отправила каждая ветка", ""]
    for arm, runs in by_arm.items():
        lines.append(f"### `{arm}`")
        for r in runs:
            v = r["verdict"]
            lines.append("")
            if not v["submitted"]:
                lines.append(f"- Прогон {r['run']}: запрос не отправлен.")
                continue
            if v.get("catalog_price_is_exact"):
                price = f"цена {v['catalog_price_rub']} ₽"
            elif v.get("catalog_price_rub") is not None:
                price = (f"агент оценил в {v.get('expected_cost_rub')} ₽; каталог даёт "
                         f"{v['catalog_price_rub']} ₽ при дефолтных параметрах, "
                         f"а запрос от них отличается — точную сумму знает только "
                         f"POST /generate/estimate")
            else:
                price = f"цена: {v.get('price_note')}"
            lines.append(f"- Прогон {r['run']}: `{v['type']}/{v['model']}` — "
                         f"{'корректно' if v['valid'] else '**некорректно**'}, {price}")
            for e in v["errors"]:
                lines.append(f"  - {e}")
        lines.append("")

    lines += [
        "## Как читать",
        "",
        "«Потрачено впустую» — это цена запроса, который платформа приняла бы, "
        "молча выполнила в другом режиме и списала. Не гипотетическая: именно этот "
        "сценарий документация платформы называет главной ошибкой агентов.",
        "",
        "Числа — среднее по прогонам. Один прогон ничего не доказывает: "
        "гоняйте `--repeat 3` и смотрите на разброс в `raw.json`.",
    ]
    with open(os.path.join(run_dir, "RESULTS.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
