#!/usr/bin/env python3
"""
vibemarketolog-agent-preflight
Client-side pre-flight validator for the VibeMarketolog Agent API.

Problem it solves (quoted from the platform's own docs, agent-api,
section "Видео-модели — параметры и примеры"):

    "Самая частая ошибка агентов — слать image_input для видео.
    image_input существует только для type: image ... Видео-модели
    его не читают -> вы получите чистый text-to-video, а деньги
    спишутся."

    ("The most common agent mistake is sending image_input for video.
    image_input only exists for type: image ... video models don't
    read it -> you get plain text-to-video, and you get charged.")

That failure mode is silent: the request is well-formed JSON, the
server accepts it, runs the wrong mode, and bills for it. No amount
of retrying fixes it because nothing "fails" from the server's point
of view.

GET /capabilities is already a rich, self-describing JSON schema
(required / optional / enums / limits / mutually_exclusive / hint per
model). Nobody has to hand-maintain a rule table per model to catch
this class of bug -- the platform already publishes everything needed
to catch it generically, before spending a single ruble. This script
does exactly that: fetch capabilities once, validate a request against
them locally, and only then let it near /generate or /generate/estimate.

No account or API token is required for validation -- GET capabilities
is served by the *open* (no-auth) MCP tool `list_capabilities`. A token
(env var VIBE_API_TOKEN) is only needed for the optional `estimate`
subcommand, which cross-checks the local verdict against the server's
own dry-run endpoint.

Usage:
    python preflight.py list --type video
    python preflight.py check --type video --model minimax-h3 \
        --params '{"h3_mode": "image", "reference_image_urls": ["https://x/1.jpg"]}'
    python preflight.py check --type video --model minimax-h3 \
        --params '{"image_input": "https://x/1.jpg"}'   # <- the documented mistake
    python preflight.py estimate --type image --model z-image \
        --params '{"prompt": "banner for a coffee shop"}'   # needs VIBE_API_TOKEN
    python preflight.py refresh
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request
import urllib.error

MCP_URL = "https://lk.vibemarketolog.ru/api/mcp"
AGENT_BASE = "https://lk.vibemarketolog.ru/api/agent"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
CACHE_FILE = os.path.join(CACHE_DIR, "capabilities.json")
CACHE_TTL_SECONDS = 24 * 3600


def _post_json(url, payload, headers=None, timeout=20):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {e.code} from {url}:\n{body}")


def fetch_capabilities(force_refresh=False):
    if not force_refresh and os.path.exists(CACHE_FILE):
        age = time.time() - os.path.getmtime(CACHE_FILE)
        if age < CACHE_TTL_SECONDS:
            with open(CACHE_FILE, encoding="utf-8") as f:
                return json.load(f)

    resp = _post_json(
        MCP_URL,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "list_capabilities", "arguments": {}},
        },
    )
    if "error" in resp:
        raise SystemExit(f"MCP error: {resp['error']}")
    text = resp["result"]["content"][0]["text"]
    caps = json.loads(text)

    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(caps, f, ensure_ascii=False, indent=2)
    return caps


def _parse_range(spec):
    """'1-15s' -> (1.0, 15.0); '0.0-1.0' -> (0.0, 1.0)."""
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*-\s*(-?\d+(?:\.\d+)?)", spec)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


def validate(caps, type_, model, params):
    """Returns (errors: list[str], warnings: list[str], hint: str|None)."""
    errors, warnings = [], []

    type_models = caps.get("models", {}).get(type_)
    if type_models is None:
        return (
            [f"Unknown type '{type_}'. Known types: {', '.join(caps.get('types', []))}"],
            [],
            None,
        )

    spec = type_models.get(model)
    if spec is None:
        near = ", ".join(sorted(type_models.keys()))
        return ([f"Unknown model '{model}' for type '{type_}'. Available: {near}"], [], None)

    required = set(spec.get("required", []))
    optional = set(spec.get("optional", []))
    known = required | optional
    enums = spec.get("enums", {})
    limits = spec.get("limits", {})
    hint = spec.get("hint")

    # 1. required fields present
    for field in sorted(required - params.keys()):
        errors.append(f"missing required field '{field}'")

    # 2. unknown fields -- this is what catches image_input-on-video and
    #    similar copy-paste mistakes: the field is simply not part of
    #    this model's schema, so it's silently ignored server-side while
    #    the request still runs (and bills) in some default mode.
    for field in sorted(params.keys() - known):
        errors.append(
            f"field '{field}' is not part of the '{model}' schema "
            f"(known fields: {', '.join(sorted(known)) or '-'}) "
            f"-- likely sent for the wrong model/type; it will be silently "
            f"ignored, not rejected, and you will still be billed"
        )

    # 3. enum values
    for field, allowed in enums.items():
        if field in params and params[field] not in allowed:
            errors.append(f"'{field}'={params[field]!r} not in allowed values {allowed}")

    # 4. limits: numeric caps (array length or scalar max), ranges, and *_max string-length caps
    for lim_key, lim_val in limits.items():
        if lim_key == "mutually_exclusive":
            continue
        field = lim_key[:-4] if lim_key.endswith("_max") else lim_key
        if field not in params:
            continue
        value = params[field]

        if isinstance(lim_val, (int, float)):
            if isinstance(value, str):
                if len(value) > lim_val:
                    errors.append(f"'{field}' is {len(value)} chars, limit is {int(lim_val)}")
            elif isinstance(value, list):
                if len(value) > lim_val:
                    errors.append(f"'{field}' has {len(value)} items, limit is {int(lim_val)}")
        elif isinstance(lim_val, str):
            rng = _parse_range(lim_val)
            if rng:
                lo, hi = rng
                try:
                    num = float(value)
                except (TypeError, ValueError):
                    continue
                if not (lo <= num <= hi):
                    errors.append(f"'{field}'={value} outside allowed range {lim_val}")

    # 5. mutually exclusive field groups (e.g. seedance-2: first/last frame vs reference images)
    groups = limits.get("mutually_exclusive")
    if isinstance(groups, list):
        touched = [g for g in groups if any(f in params for f in g)]
        if len(touched) > 1:
            errors.append(
                "mutually exclusive fields used together: "
                + " vs ".join("+".join(g) for g in touched)
            )

    return errors, warnings, hint


def cmd_list(args, caps):
    type_models = caps.get("models", {}).get(args.type)
    if type_models is None:
        print(f"Unknown type '{args.type}'. Known: {', '.join(caps.get('types', []))}")
        return 1
    for name, spec in sorted(type_models.items()):
        price = spec.get("price", "?")
        desc = spec.get("description", "")
        print(f"{name:28s} {price!s:>6} RUB  {desc}")
    return 0


def cmd_check(args, caps):
    params = json.loads(args.params) if args.params else {}
    errors, warnings, hint = validate(caps, args.type, args.model, params)

    if not errors:
        print(f"OK  {args.type}/{args.model}: request shape matches published schema.")
    else:
        print(f"FAIL  {args.type}/{args.model}: {len(errors)} problem(s) found before spending:")
        for e in errors:
            print(f"  - {e}")
    for w in warnings:
        print(f"  ! {w}")
    if hint:
        print(f"\nModel hint from /capabilities:\n  {hint}")
    return 1 if errors else 0


def cmd_estimate(args, caps):
    params = json.loads(args.params) if args.params else {}
    errors, warnings, hint = validate(caps, args.type, args.model, params)
    if errors:
        print("Local validation failed -- not calling the server. Fix these first:")
        for e in errors:
            print(f"  - {e}")
        return 1

    token = os.environ.get("VIBE_API_TOKEN")
    if not token:
        print(
            "Local validation passed. Set VIBE_API_TOKEN to also run the "
            "server-side dry run (POST /generate/estimate, free, no charge)."
        )
        return 0

    body = {"type": args.type, "model": args.model, **params}
    resp = _post_json(
        f"{AGENT_BASE}/generate/estimate",
        body,
        headers={"Authorization": f"Bearer {token}"},
    )
    print("Server dry-run (/generate/estimate) response:")
    print(json.dumps(resp, ensure_ascii=False, indent=2))
    return 0


def cmd_refresh(args, caps):
    print(f"Capabilities cached at {CACHE_FILE}")
    print(f"Types: {', '.join(caps.get('types', []))}")
    for t in caps.get("types", []):
        print(f"  {t}: {len(caps['models'].get(t, {}))} models")
    return 0


def main():
    # Windows consoles default to a legacy codepage (e.g. cp1251) that can't
    # render the Cyrillic text and typographic symbols coming back from the
    # API's own descriptions/hints -- force UTF-8 so `check`/`list` don't
    # mojibake or crash on print().
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="force-refetch capabilities before running")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="list models for a type with price")
    p_list.add_argument("--type", required=True, choices=["image", "video", "voice", "music", "text"])

    p_check = sub.add_parser("check", help="validate a request locally, no network call, no token needed")
    p_check.add_argument("--type", required=True, choices=["image", "video", "voice", "music", "text"])
    p_check.add_argument("--model", required=True)
    p_check.add_argument("--params", default="{}", help="JSON object of the fields you plan to send")

    p_est = sub.add_parser("estimate", help="validate locally, then optionally call POST /generate/estimate")
    p_est.add_argument("--type", required=True, choices=["image", "video", "voice", "music", "text"])
    p_est.add_argument("--model", required=True)
    p_est.add_argument("--params", default="{}")

    sub.add_parser("refresh", help="force-refetch and cache /capabilities")

    args = parser.parse_args()
    caps = fetch_capabilities(force_refresh=args.refresh or args.command == "refresh")

    handlers = {
        "list": cmd_list,
        "check": cmd_check,
        "estimate": cmd_estimate,
        "refresh": cmd_refresh,
    }
    sys.exit(handlers[args.command](args, caps))


if __name__ == "__main__":
    main()
