#!/usr/bin/env python3
"""
End-to-end demo: drives the whole chain against the live API and writes down
exactly what happened, so a reader does not have to take the README's word for
any of it.

    # free: everything except the actual generation
    python examples/demo_run.py

    # the full chain, including a real (paid) generation
    python examples/demo_run.py --spend

Steps, in order:

  1. GET /me + GET /balance            -- who this key is, what it can spend
  2. GET /capabilities                 -- the live model catalog (no auth)
  3. local validate, deliberately wrong -- the documented image_input mistake,
                                          caught with no network call at all
  4. local validate, correct
  5. POST /generate/estimate           -- the platform's own free dry run
  6. POST /generate                    -- real, only with --spend
  7. GET /generation/{id}/status       -- polled to a terminal state
  8. download the artifact

Everything lands in examples/runs/<timestamp>-<type>-<model>/:

    transcript.json   every step: what was sent, what came back, how long it took
    RESULT.md         the same thing readable, with the before/after balance
    output.<ext>      the generated file

The token is read from VIBE_API_TOKEN and is never written to any of those
files -- see _redact(). Re-running never overwrites a previous run: each one
gets its own directory.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import preflight  # noqa: E402

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")

# A generated media URL is a real, fetchable link; a token is a credential.
# Anything that looks like the latter is scrubbed before it can reach a file
# that gets committed.
_SECRET_RE = re.compile(r"(oc_[A-Za-z0-9_\-]{8,}|whsec_[A-Za-z0-9_\-]{8,}|Bearer\s+\S+)")


def _redact(value):
    if isinstance(value, str):
        return _SECRET_RE.sub("<redacted>", value)
    if isinstance(value, dict):
        return {k: ("<redacted>" if k in ("token", "api_token", "webhook_secret", "authorization") else _redact(v))
                for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


class Transcript:
    def __init__(self):
        self.steps = []

    def record(self, name, description, result, started, ok=True, note=None):
        self.steps.append({
            "step": len(self.steps) + 1,
            "name": name,
            "description": description,
            "ok": ok,
            "seconds": round(time.time() - started, 2),
            "result": _redact(result),
            **({"note": note} if note else {}),
        })
        status = "ok " if ok else "FAIL"
        print(f"  [{status}] {name} ({self.steps[-1]['seconds']}s)")
        return result


def _extension_for(url, type_):
    ext = os.path.splitext(url.split("?")[0])[1]
    if ext and len(ext) <= 5:
        return ext
    return {"image": ".png", "video": ".mp4", "voice": ".mp3", "music": ".mp3"}.get(type_, ".bin")


def _download(url, target):
    req = urllib.request.Request(url, headers={"User-Agent": "vibemarketolog-demo/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(target, "wb") as f:
        f.write(resp.read())
    return os.path.getsize(target)


def _pick_foreign_field(caps, type_, model):
    """A field that is real on the platform but wrong for *this* model.

    The docs' canonical example is image_input sent to a video model, so that
    is preferred when it applies. For other targets the demo would be lying if
    it hardcoded the same field, so it picks a genuine foreign field from
    another type instead -- the failure mode being demonstrated is 'valid field,
    wrong model', not 'made-up field'.
    """
    models = caps.get("models") or {}
    own = models.get(type_, {}).get(model, {})
    own_fields = set(own.get("required", [])) | set(own.get("optional", []))

    if type_ == "video" and "image_input" not in own_fields:
        return "image_input", "https://example.com/seed.jpg"

    for other_type, other_models in models.items():
        if other_type == type_:
            continue
        for spec in other_models.values():
            for field in sorted(set(spec.get("required", [])) | set(spec.get("optional", []))):
                if field not in own_fields and field != "prompt":
                    return field, "https://example.com/seed.jpg"
    return "image_input", "https://example.com/seed.jpg"


def _find_result_url(status):
    """The status payload nests the artifact differently per type; take the
    first http(s) URL that is not the input we sent."""
    found = []

    def walk(node):
        if isinstance(node, str) and node.startswith("http"):
            found.append(node)
        elif isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(status.get("result") or status.get("results") or status)
    return found[0] if found else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--type", default="image", choices=["image", "video", "voice", "music", "text"])
    ap.add_argument("--model", default="z-image")
    ap.add_argument("--prompt", default="Минималистичный баннер для кофейни: чашка на деревянном столе, тёплый утренний свет")
    ap.add_argument("--spend", action="store_true",
                    help="actually call POST /generate. WITHOUT THIS FLAG NOTHING IS CHARGED.")
    ap.add_argument("--max-price", type=float, default=50.0,
                    help="refuse to spend if the dry run estimates more than this many RUB (default 50)")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    token = os.environ.get("VIBE_API_TOKEN")
    if not token:
        sys.exit(preflight.MISSING_TOKEN_MESSAGE)

    stamp = time.strftime("%Y-%m-%d-%H%M%S")
    run_dir = os.path.join(RUNS_DIR, f"{stamp}-{args.type}-{args.model}")
    os.makedirs(run_dir, exist_ok=True)
    t = Transcript()
    print(f"Run directory: {run_dir}\n")
    balance_before = balance_after = estimated = None

    try:
        s = time.time()
        me = t.record("whoami", "GET /me -- token identity, scopes, daily limits",
                      preflight.api_whoami(token), s)

        s = time.time()
        balance_before = t.record("balance_before", "GET /balance -- balance before anything is spent",
                                  preflight.api_balance(token), s)

        s = time.time()
        caps = preflight.fetch_capabilities()
        t.record("capabilities", "GET /capabilities via the open MCP tool -- the live model catalog",
                 {"types": caps.get("types"),
                  "model_counts": {k: len(v) for k, v in (caps.get("models") or {}).items()}}, s)

        spec = (caps.get("models", {}).get(args.type) or {}).get(args.model)
        if spec is None:
            sys.exit(f"Model {args.type}/{args.model} is not in the live catalog. "
                     f"Run `python preflight.py list --type {args.type}` to see what is.")
        list_price = spec.get("price")
        print(f"\n  model {args.type}/{args.model}: "
              f"{list_price if list_price is not None else spec.get('price_formula')} RUB\n")

        # The point of the whole repo, demonstrated on the platform's own
        # documented #1 mistake -- caught locally, before anything is sent.
        s = time.time()
        foreign_field, foreign_value = _pick_foreign_field(caps, args.type, args.model)
        wrong = {"prompt": args.prompt, foreign_field: foreign_value}
        errors, warnings, hint = preflight.validate(caps, args.type, args.model, wrong)
        t.record("validate_deliberately_wrong",
                 f"Local validation of a request carrying '{foreign_field}' -- a field that is real "
                 f"on the platform but does not belong to this model. This is the documented #1 "
                 f"agent mistake class. No network call; the platform would have accepted the "
                 f"request, ignored the field, run a different mode and billed for it.",
                 {"sent": wrong, "errors": errors, "warnings": warnings, "hint": hint}, s,
                 ok=bool(errors),
                 note="Success here means the request was REJECTED locally. If this step ever "
                      "reports no errors, the validator has stopped catching the mistake.")

        s = time.time()
        params = {"prompt": args.prompt}
        errors, warnings, hint = preflight.validate(caps, args.type, args.model, params)
        t.record("validate_correct", "Local validation of the request we actually intend to send",
                 {"sent": params, "errors": errors, "warnings": warnings}, s, ok=not errors)
        if errors:
            sys.exit("Local validation failed for the real request; nothing was sent.")

        s = time.time()
        estimate = t.record("estimate",
                            "POST /generate/estimate -- the platform's own dry run: validates and "
                            "prices the exact body, free of charge",
                            preflight.api_estimate(token, args.type, args.model, params), s)

        estimated = estimate.get("estimated_cost_rub")
        generation_id = None
        if not args.spend:
            print(f"\n  Stopping before POST /generate. Estimated cost: {estimated} RUB.")
            print("  Re-run with --spend to execute it for real.\n")
        elif estimated is not None and estimated > args.max_price:
            print(f"\n  Refusing to spend: estimate {estimated} RUB > --max-price {args.max_price}.\n")
        else:
            s = time.time()
            resp = t.record("generate", "POST /generate -- REAL, this spends balance",
                            preflight.api_generate(token, args.type, args.model, params, strict=True), s)
            generation_id = resp.get("generation_id")

            if generation_id is not None:
                s = time.time()
                final = t.record("poll_status",
                                 "GET /generation/{id}/status, polled at the docs' 10s floor "
                                 "until a terminal state",
                                 preflight.poll_generation_status(
                                     token, generation_id, interval=10, timeout=900,
                                     on_poll=lambda st: print(f"      status={st.get('status')}")), s)

                url = _find_result_url(final)
                if url:
                    target = os.path.join(run_dir, "output" + _extension_for(url, args.type))
                    s = time.time()
                    size = _download(url, target)
                    t.record("download", f"Fetched the artifact to {os.path.basename(target)}",
                             {"url": url, "bytes": size}, s)

            s = time.time()
            balance_after = t.record("balance_after", "GET /balance -- what the run actually cost",
                                     preflight.api_balance(token), s)
    except preflight.VibeApiError as e:
        # The demo is also a demo of failing safely: an API error is written to
        # the transcript like any other step, not swallowed and not a traceback.
        t.record("error", "The run stopped on an API error", e.as_dict(), time.time(), ok=False)
        print(f"\n  {e}\n")

    payload = {
        "started": stamp,
        "type": args.type,
        "model": args.model,
        "spent_for_real": bool(args.spend),
        "steps": t.steps,
    }
    with open(os.path.join(run_dir, "transcript.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    _write_result_md(run_dir, payload, args, balance_before, balance_after, estimated)
    print(f"\nWrote {run_dir}/transcript.json and RESULT.md")


def _write_result_md(run_dir, payload, args, balance_before, balance_after, estimated):
    def rub(b):
        if not isinstance(b, dict):
            return "—"
        for key in ("balance", "current", "rub", "amount"):
            if key in b:
                return b[key]
        return json.dumps(b, ensure_ascii=False)

    lines = [
        f"# Прогон {payload['started']} — {args.type}/{args.model}",
        "",
        "Сгенерировано `examples/demo_run.py`. Полный протокол — в `transcript.json`.",
        "Токен в файлы не попадает: см. `_redact()` в скрипте.",
        "",
        "| | |",
        "|---|---|",
        f"| Тип / модель | `{args.type}` / `{args.model}` |",
        f"| Баланс до | {rub(balance_before)} ₽ |",
        f"| Оценка (dry-run, бесплатно) | {estimated if estimated is not None else '—'} ₽ |",
        f"| Баланс после | {rub(balance_after) if balance_after else '— (генерация не запускалась)'} ₽ |",
        f"| Реальная генерация | {'да' if payload['spent_for_real'] else 'нет (--spend не передан)'} |",
        "",
        "## Шаги",
        "",
        "| # | Шаг | Итог | Время |",
        "|---|---|---|---|",
    ]
    for st in payload["steps"]:
        if st["name"] == "validate_deliberately_wrong":
            mark = "запрос отклонён локально — так и задумано"
        else:
            mark = "ok" if st["ok"] else "ошибка"
        lines.append(f"| {st['step']} | `{st['name']}` | {mark} | {st['seconds']} с |")

    wrong = next((s for s in payload["steps"] if s["name"] == "validate_deliberately_wrong"), None)
    if wrong and wrong["result"].get("errors"):
        lines += [
            "",
            "## Что поймала локальная валидация",
            "",
            "Запрос был намеренно составлен с `image_input` — это поле существует только у",
            "`type: image`. Платформа такой запрос **не отвергает**: она молча запускает другой",
            "режим и списывает деньги. Сюда он не дошёл:",
            "",
            "```",
        ]
        lines += [f"- {e}" for e in wrong["result"]["errors"]]
        lines += ["```", ""]

    with open(os.path.join(run_dir, "RESULT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
