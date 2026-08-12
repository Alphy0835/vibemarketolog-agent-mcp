#!/usr/bin/env python3
"""
vibemarketolog-agent-preflight
Client-side pre-flight validator, and thin authenticated client, for the
VibeMarketolog Agent API.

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
them locally, and only then let it near /generate.

No account or API token is required for `list`/`check`/`refresh` --
GET capabilities is served by the *open* (no-auth) MCP tool
`list_capabilities`. A token (env var VIBE_API_TOKEN) is required for
every subcommand that actually talks to the authenticated API:
`whoami`, `balance`, `upload`, `estimate`, `generate`, `status`,
`webhook-test`. The token is only ever read from the environment --
it is never written to disk (the capabilities cache holds no
authenticated data).

Usage (no token needed):
    python preflight.py list --type video
    python preflight.py check --type video --model minimax-h3 \
        --params '{"h3_mode": "image", "reference_image_urls": ["https://x/1.jpg"]}'
    python preflight.py check --type video --model minimax-h3 \
        --params '{"image_input": "https://x/1.jpg"}'   # <- the documented mistake
    python preflight.py refresh

Usage (needs VIBE_API_TOKEN):
    export VIBE_API_TOKEN=oc_...
    python preflight.py whoami
    python preflight.py balance
    python preflight.py upload --file ./seed.png
    python preflight.py estimate --type image --model z-image --params '{"prompt": "banner for a coffee shop"}'
    python preflight.py generate --type image --model z-image --params '{"prompt": "banner for a coffee shop"}' --strict
    python preflight.py status --id 5811 --wait
    python preflight.py webhook-test --callback-url https://your-host/webhook
"""
import argparse
import difflib
import hashlib
import hmac
import json
import mimetypes
import os
import re
import sys
import time
import urllib.request
import urllib.error
import uuid

MCP_URL = "https://lk.vibemarketolog.ru/api/mcp"
AGENT_BASE = "https://lk.vibemarketolog.ru/api/agent"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
CACHE_FILE = os.path.join(CACHE_DIR, "capabilities.json")
CACHE_TTL_SECONDS = 24 * 3600

# The docs' own required retry schedule for 429/503: honor Retry-After if the
# server sends one, else back off 1/2/4/8s, and give up after 5 attempts.
RETRY_BACKOFF = [1, 2, 4, 8]
RETRY_MAX_ATTEMPTS = 5

# POST /generate with type=text is synchronous -- the model's whole answer comes
# back in the same response, and with a large max_tokens (+ thinking=true) that
# can legitimately take minutes. A short read timeout there doesn't fail safe:
# the server has already accepted and billed the call, the client just stops
# listening. Give spending calls their own, much longer budget.
DEFAULT_TIMEOUT = 20
GENERATE_TIMEOUT = 300


class VibeApiError(Exception):
    """An API or network failure.

    Deliberately an Exception and not SystemExit: this module is imported by
    tools/mcp_server.py, which runs as a long-lived process serving an MCP
    client. A SystemExit here would unwind past that server's `except
    Exception` handler (SystemExit derives from BaseException) and kill the
    whole server on something as routine as a 402 or an expired token. Callers
    that want process exit -- i.e. the CLI in main() -- opt into it explicitly.

    `may_have_charged` is set when the failure happened on a call that spends
    balance and whose outcome is therefore unknown: the request may have
    reached the server, run, and billed before the connection died.
    """

    def __init__(self, message, status=None, body=None, url=None, may_have_charged=False):
        super().__init__(message)
        self.status = status
        self.body = body
        self.url = url
        self.may_have_charged = may_have_charged

    def as_dict(self):
        out = {"error": str(self)}
        if self.status is not None:
            out["status"] = self.status
        if self.may_have_charged:
            out["may_have_charged"] = True
        return out


def _error_body(http_error):
    """Read an HTTPError's body without assuming it has one.

    A 402 or a 502 from a proxy can arrive with no payload at all, and on
    Python 3.8 calling .read() on such an HTTPError raises KeyError('file')
    from inside tempfile rather than returning b"". Losing the real status
    code to a KeyError while reporting it is a poor trade.
    """
    try:
        raw = http_error.read()
    except Exception:
        return ""
    return raw.decode("utf-8", errors="replace") if raw else ""


def _retry_after_seconds(http_error, body_text, attempt):
    """Retry-After header, else a `retry_after` field in the JSON body, else
    the docs' fixed 1/2/4/8s schedule."""
    retry_hdr = http_error.headers.get("Retry-After") if http_error.headers else None
    if retry_hdr:
        try:
            return float(retry_hdr)
        except ValueError:
            pass
    try:
        return float(json.loads(body_text).get("retry_after"))
    except (ValueError, TypeError, json.JSONDecodeError, AttributeError):
        return RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)]


def _http_json(method, url, payload=None, headers=None, timeout=DEFAULT_TIMEOUT, spends=False):
    """Send one JSON request, with the docs' retry schedule.

    `spends=True` marks a call that moves money (POST /generate). Such a call
    is NOT retried on a timeout, a dropped connection, or a 503: any of those
    can happen *after* the server accepted, ran, and billed the request, so an
    automatic retry is a duplicate-charge generator. 429 is still retried --
    a rate-limited request is rejected before it does any work, so replaying
    it is safe. Everything else (GETs, the free dry-run, webhook-test) is
    idempotent enough to retry on all of the above.
    """
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    charge_note = (
        " -- this call spends balance and its outcome is UNKNOWN: the request may "
        "have reached the server, run, and been billed before the connection died. "
        "Do not retry it blindly -- check `preflight.py balance` (or the platform's "
        "generation history) first."
    )
    for attempt in range(RETRY_MAX_ATTEMPTS):
        req = urllib.request.Request(url, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            body_text = _error_body(e)
            retryable = e.code == 429 or (e.code == 503 and not spends)
            if retryable and attempt < RETRY_MAX_ATTEMPTS - 1:
                wait = _retry_after_seconds(e, body_text, attempt)
                print(f"  ...HTTP {e.code}, retrying in {wait:.0f}s (attempt {attempt + 1}/{RETRY_MAX_ATTEMPTS})", file=sys.stderr)
                time.sleep(wait)
                continue
            note = charge_note if (spends and e.code == 503) else ""
            raise VibeApiError(
                f"HTTP {e.code} from {url}:\n{body_text}{note}",
                status=e.code, body=body_text, url=url,
                may_have_charged=spends and e.code == 503,
            )
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if not spends and attempt < RETRY_MAX_ATTEMPTS - 1:
                wait = RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)]
                print(f"  ...network error ({e}), retrying in {wait}s (attempt {attempt + 1}/{RETRY_MAX_ATTEMPTS})", file=sys.stderr)
                time.sleep(wait)
                continue
            attempts = attempt + 1
            raise VibeApiError(
                f"Network error calling {url} after {attempts} attempt(s): {e}"
                + (charge_note if spends else ""),
                url=url, may_have_charged=spends,
            )
    raise VibeApiError(f"Gave up after {RETRY_MAX_ATTEMPTS} attempts: {url}", url=url)


def _post_json(url, payload, headers=None, timeout=DEFAULT_TIMEOUT, spends=False):
    return _http_json("POST", url, payload, headers, timeout, spends=spends)


def _get_json(url, headers=None, timeout=DEFAULT_TIMEOUT):
    return _http_json("GET", url, None, headers, timeout)


def _post_multipart(url, filepath, field_name="file", headers=None, timeout=60):
    if not os.path.isfile(filepath):
        raise VibeApiError(f"File not found: {filepath}")
    boundary = uuid.uuid4().hex
    filename = os.path.basename(filepath)
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    with open(filepath, "rb") as f:
        file_bytes = f.read()

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    # Upload is free and idempotent (it returns a fresh URL each time), so it
    # gets the same 429/503 retry treatment as the JSON GETs.
    for attempt in range(RETRY_MAX_ATTEMPTS):
        req = urllib.request.Request(url, data=body, method="POST")
        req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body_text = _error_body(e)
            if e.code in (429, 503) and attempt < RETRY_MAX_ATTEMPTS - 1:
                wait = _retry_after_seconds(e, body_text, attempt)
                print(f"  ...HTTP {e.code}, retrying in {wait:.0f}s (attempt {attempt + 1}/{RETRY_MAX_ATTEMPTS})", file=sys.stderr)
                time.sleep(wait)
                continue
            raise VibeApiError(f"HTTP {e.code} from {url}:\n{body_text}", status=e.code, body=body_text, url=url)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < RETRY_MAX_ATTEMPTS - 1:
                wait = RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)]
                print(f"  ...network error ({e}), retrying in {wait}s (attempt {attempt + 1}/{RETRY_MAX_ATTEMPTS})", file=sys.stderr)
                time.sleep(wait)
                continue
            raise VibeApiError(f"Network error uploading to {url}: {e}", url=url)
    raise VibeApiError(f"Gave up after {RETRY_MAX_ATTEMPTS} attempts: {url}", url=url)


MISSING_TOKEN_MESSAGE = (
    "VIBE_API_TOKEN is not set -- this command calls an authenticated endpoint. "
    "Get a key at https://lk.vibemarketolog.ru/#agent -> API-ключи, then export it "
    "in your shell (never commit it to a file)."
)


def _token():
    token = os.environ.get("VIBE_API_TOKEN")
    if not token:
        raise VibeApiError(MISSING_TOKEN_MESSAGE)
    return token


def _auth_headers(token):
    return {"Authorization": f"Bearer {token}"}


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
        raise VibeApiError(f"MCP error from {MCP_URL}: {resp['error']}", url=MCP_URL)
    try:
        text = resp["result"]["content"][0]["text"]
        caps = json.loads(text)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
        raise VibeApiError(
            f"Unexpected list_capabilities response shape from {MCP_URL} ({e}). "
            "The platform may have changed the tool's output format.", url=MCP_URL
        )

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


def _limit_target(lim_key):
    """A limits key -> (field it constrains, 'max' | 'min').

    'prompt_max' -> ('prompt', 'max'); 'layers_min' -> ('layers', 'min');
    a bare 'max_tokens' or 'image_input' -> itself, as an upper bound.
    """
    if lim_key.endswith("_max"):
        return lim_key[:-4], "max"
    if lim_key.endswith("_min"):
        return lim_key[:-4], "min"
    return lim_key, "max"


def _is_number(value):
    # bool is an int subclass in Python; a True/False flag is not a magnitude.
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _where_else_is_field(caps, field, current_type, current_model):
    """Find which other type/model actually accepts `field`.

    This is what turns 'unknown field' into an actionable message: the
    documented #1 agent mistake (image_input on a video model) is a field
    that is perfectly real -- just for a different type. Saying *where* it
    is real is the difference between the agent guessing and the agent
    fixing it.
    """
    hits = []
    for type_name, models in (caps.get("models") or {}).items():
        if not isinstance(models, dict):
            continue
        names = [
            m for m, s in models.items()
            if isinstance(s, dict) and field in set(s.get("required", [])) | set(s.get("optional", []))
            and not (type_name == current_type and m == current_model)
        ]
        if names:
            hits.append((type_name, sorted(names)))
    return hits


# Fields that live in the request body next to `type` and `model` rather than
# in a model's own schema (see api_generate: body = {type, model, **params} plus
# these). They are legitimate everywhere, so they must never be reported as
# unknown -- doing so tells an agent to remove `strict`, which is the exact
# protection this repo exists to switch on. Found by the benchmark: an agent
# that had read the whole docs page enabled strict, and the validator called it
# a mistake.
BODY_CONTROL_FIELDS = {"strict", "callback_url"}
# These two are passed separately; repeating them inside params is not an error
# on the wire (it lands in the same body) but it silently overrides the explicit
# argument, so it is worth saying out loud.
BODY_ROUTING_FIELDS = {"type", "model"}


def validate(caps, type_, model, params):
    """Returns (errors: list[str], warnings: list[str], hint: str|None)."""
    errors, warnings = [], []

    if not isinstance(params, dict):
        return ([f"params must be a JSON object of field->value, got {type(params).__name__}"], [], None)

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
    for field in sorted(params.keys() & BODY_ROUTING_FIELDS):
        warnings.append(
            f"'{field}' is passed separately and does not belong in params -- "
            f"the copy inside params wins and silently overrides '{type_ if field == 'type' else model}'"
        )

    for field in sorted(params.keys() - known - BODY_CONTROL_FIELDS - BODY_ROUTING_FIELDS):
        msg = (
            f"field '{field}' is not part of the '{model}' schema "
            f"(known fields: {', '.join(sorted(known)) or '-'}) "
            f"-- it will be silently ignored, not rejected, and you will still be billed"
        )
        elsewhere = _where_else_is_field(caps, field, type_, model)
        if elsewhere:
            where = "; ".join(
                f"type='{t}' ({', '.join(ms[:4])}{', ...' if len(ms) > 4 else ''})"
                for t, ms in elsewhere
            )
            msg += f". That field IS real, but for {where} -- you are on the wrong type/model"
        else:
            close = difflib.get_close_matches(field, sorted(known), n=2, cutoff=0.7)
            if close:
                msg += f". Did you mean {' or '.join(repr(c) for c in close)}?"
        errors.append(msg)

    # 3. enum values
    for field, allowed in enums.items():
        if field in params and params[field] not in allowed:
            errors.append(f"'{field}'={params[field]!r} not in allowed values {allowed}")

    # 4. limits. A numeric limit constrains whichever shape the field has:
    #    a string's length, an array's item count, or -- the case that used to
    #    fall through -- a plain number's magnitude. That last one is not
    #    cosmetic: motion-control-720p bills `ceil(min(max(video_duration,3),30)) * 15 RUB`
    #    per second and caps video_duration_max at 30, and text models hold a
    #    balance reserve sized by max_tokens. A string limit like '1-15s' or
    #    '0.0-1.0' is a range, checked at both ends.
    for lim_key, lim_val in limits.items():
        if lim_key == "mutually_exclusive":
            continue
        field, bound = _limit_target(lim_key)
        if field not in params:
            continue
        value = params[field]

        if isinstance(lim_val, (int, float)):
            if isinstance(value, str):
                if len(value) > lim_val:
                    errors.append(f"'{field}' is {len(value)} chars, limit is {int(lim_val)}")
            elif isinstance(value, list):
                if bound == "min" and len(value) < lim_val:
                    errors.append(f"'{field}' has {len(value)} items, minimum is {int(lim_val)}")
                elif bound == "max" and len(value) > lim_val:
                    errors.append(f"'{field}' has {len(value)} items, limit is {int(lim_val)}")
            elif _is_number(value):
                if bound == "min" and value < lim_val:
                    errors.append(f"'{field}'={value} is below the minimum of {lim_val} ({lim_key})")
                elif bound == "max" and value > lim_val:
                    errors.append(f"'{field}'={value} exceeds the maximum of {lim_val} ({lim_key})")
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


# --------------------------------------------------------------------------
# authenticated API calls -- everything below needs VIBE_API_TOKEN
# --------------------------------------------------------------------------

def api_whoami(token):
    return _get_json(f"{AGENT_BASE}/me", headers=_auth_headers(token))


def api_balance(token):
    return _get_json(f"{AGENT_BASE}/balance", headers=_auth_headers(token))


def api_upload_media(token, filepath):
    return _post_multipart(f"{AGENT_BASE}/upload-media", filepath, headers=_auth_headers(token))


def api_estimate(token, type_, model, params):
    return _post_json(
        f"{AGENT_BASE}/generate/estimate",
        {"type": type_, "model": model, **params},
        headers=_auth_headers(token),
    )


def api_generate(token, type_, model, params, strict=False, callback_url=None):
    body = {"type": type_, "model": model, **params}
    if strict:
        body["strict"] = True
    if callback_url:
        body["callback_url"] = callback_url
    # spends=True: never auto-retried on a timeout / dropped connection / 503.
    # timeout=GENERATE_TIMEOUT: type=text answers synchronously and can run for
    # minutes; giving up at 20s would abandon a call the server already billed.
    return _post_json(
        f"{AGENT_BASE}/generate", body, headers=_auth_headers(token),
        timeout=GENERATE_TIMEOUT, spends=True,
    )


def api_generation_status(token, generation_id):
    return _get_json(f"{AGENT_BASE}/generation/{generation_id}/status", headers=_auth_headers(token))


def poll_generation_status(token, generation_id, interval=15, timeout=600, on_poll=None):
    """Poll GET /generation/{id}/status until a terminal state. The docs ask
    agents not to poll more often than once every 10-20s (faster polling
    that fails/hits limits repeatedly can trip `key_cooling_down`), so the
    interval is floored at 10s regardless of what's passed in."""
    interval = max(10, interval)
    deadline = time.time() + max(timeout, interval)
    while True:
        status = api_generation_status(token, generation_id)
        if on_poll:
            on_poll(status)
        if status.get("status") in ("complete", "error"):
            return status
        if time.time() >= deadline:
            return status
        time.sleep(interval)


def api_webhook_test(token, callback_url):
    return _post_json(
        f"{AGENT_BASE}/webhook-test",
        {"callback_url": callback_url},
        headers=_auth_headers(token),
    )


def verify_webhook_signature(secret, body_bytes, signature_hex):
    """Exactly the docs' 'Верификация подписи' recipe:
    signature = hex(hmac_sha256(raw_request_body_bytes, webhook_secret))

    `secret` is the webhook_secret issued once at token creation. For
    legacy tokens (created before 2026-07-09, no dedicated webhook_secret),
    pass hashlib.sha256(raw_api_token.encode()).hexdigest() instead.
    Always verify against the raw body bytes, before JSON-parsing them.
    """
    expected = hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature_hex)


# --------------------------------------------------------------------------
# CLI subcommands
# --------------------------------------------------------------------------

def cmd_list(args, caps):
    type_models = caps.get("models", {}).get(args.type)
    if type_models is None:
        print(f"Unknown type '{args.type}'. Known: {', '.join(caps.get('types', []))}")
        return 1
    for name, spec in sorted(type_models.items()):
        # Per-second models (motion-control-*, some video) carry price: null and
        # a price_formula instead -- printing "None RUB" for those hides exactly
        # the models whose cost depends on a parameter you are about to choose.
        price = spec.get("price")
        cost = f"{price!s:>8} RUB" if price is not None else f"{spec.get('price_formula', '?'):>12}"
        print(f"{name:28s} {cost}  {spec.get('description', '')}")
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

    print(json.dumps(api_estimate(token, args.type, args.model, params), ensure_ascii=False, indent=2))
    return 0


def cmd_refresh(args, caps):
    print(f"Capabilities cached at {CACHE_FILE}")
    print(f"Types: {', '.join(caps.get('types', []))}")
    for t in caps.get("types", []):
        print(f"  {t}: {len(caps['models'].get(t, {}))} models")
    return 0


def cmd_whoami(args, caps):
    print(json.dumps(api_whoami(_token()), ensure_ascii=False, indent=2))
    return 0


def cmd_balance(args, caps):
    print(json.dumps(api_balance(_token()), ensure_ascii=False, indent=2))
    return 0


def cmd_upload(args, caps):
    print(json.dumps(api_upload_media(_token(), args.file), ensure_ascii=False, indent=2))
    return 0


def cmd_generate(args, caps):
    params = json.loads(args.params) if args.params else {}
    errors, warnings, hint = validate(caps, args.type, args.model, params)
    if errors:
        print("Local validation failed -- not calling the server, nothing charged. Fix these first:")
        for e in errors:
            print(f"  - {e}")
        return 1

    token = _token()
    resp = api_generate(token, args.type, args.model, params, strict=args.strict, callback_url=args.callback_url)
    print("POST /generate response:")
    print(json.dumps(resp, ensure_ascii=False, indent=2))

    gen_id = resp.get("generation_id")
    if args.wait and gen_id is not None:
        interval = max(10, args.poll_interval)
        print(f"\nPolling generation {gen_id} every {interval}s until done (max {args.poll_timeout}s)...")
        final = poll_generation_status(
            token, gen_id, interval=args.poll_interval, timeout=args.poll_timeout,
            on_poll=lambda s: print(f"  status={s.get('status')}"),
        )
        print("\nFinal status:")
        print(json.dumps(final, ensure_ascii=False, indent=2))
    elif args.wait and args.type == "text":
        print("\n(--wait ignored: type=text is synchronous, the result is already above.)")
    return 0


def cmd_status(args, caps):
    token = _token()
    if args.wait:
        final = poll_generation_status(
            token, args.id, interval=args.poll_interval, timeout=args.poll_timeout,
            on_poll=lambda s: print(f"  status={s.get('status')}"),
        )
        print(json.dumps(final, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(api_generation_status(token, args.id), ensure_ascii=False, indent=2))
    return 0


def cmd_webhook_test(args, caps):
    resp = api_webhook_test(_token(), args.callback_url)
    print(json.dumps(resp, ensure_ascii=False, indent=2))
    if os.environ.get("VIBE_WEBHOOK_SECRET"):
        print(
            "\nNote: signature_sent above is computed over the raw JSON bytes "
            "delivered to your callback_url -- this CLI never sees those bytes, "
            "so it can't re-verify it for you here. Call verify_webhook_signature() "
            "from preflight.py inside your actual webhook receiver, on the raw "
            "request body, before you parse it as JSON."
        )
    return 0


NEEDS_CAPABILITIES = {"list", "check", "estimate", "generate", "refresh"}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="force-refetch capabilities before running")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="list models for a type with price (no token needed)")
    p_list.add_argument("--type", required=True, choices=["image", "video", "voice", "music", "text"])

    p_check = sub.add_parser("check", help="validate a request locally, no network call, no token needed")
    p_check.add_argument("--type", required=True, choices=["image", "video", "voice", "music", "text"])
    p_check.add_argument("--model", required=True)
    p_check.add_argument("--params", default="{}", help="JSON object of the fields you plan to send")

    sub.add_parser("refresh", help="force-refetch and cache /capabilities (no token needed)")

    sub.add_parser("whoami", help="GET /me -- token info, limits, Yandex OAuth status [needs VIBE_API_TOKEN]")
    sub.add_parser("balance", help="GET /balance -- current balance in RUB [needs VIBE_API_TOKEN]")

    p_upload = sub.add_parser("upload", help="POST /upload-media -- upload a local file, get a stable URL back [needs VIBE_API_TOKEN]")
    p_upload.add_argument("--file", required=True, help="path to a local image/video/audio file")

    p_est = sub.add_parser("estimate", help="validate locally, then POST /generate/estimate -- free dry-run [needs VIBE_API_TOKEN]")
    p_est.add_argument("--type", required=True, choices=["image", "video", "voice", "music", "text"])
    p_est.add_argument("--model", required=True)
    p_est.add_argument("--params", default="{}")

    p_gen = sub.add_parser("generate", help="validate locally, then POST /generate for real -- THIS SPENDS MONEY [needs VIBE_API_TOKEN]")
    p_gen.add_argument("--type", required=True, choices=["image", "video", "voice", "music", "text"])
    p_gen.add_argument("--model", required=True)
    p_gen.add_argument("--params", default="{}")
    p_gen.add_argument("--callback-url", help="webhook URL for the result; must be a public host")
    p_gen.add_argument("--strict", dest="strict", action="store_true", default=True, help="reject unknown/incompatible fields with HTTP 422 before charging, instead of silently ignoring them (default: on -- matches the platform's own recommended safety default and the MCP tool's default)")
    p_gen.add_argument("--no-strict", dest="strict", action="store_false", help="allow unknown/incompatible fields to be silently ignored instead of rejected with 422 (NOT recommended -- this is the documented #1 agent mistake class)")
    p_gen.add_argument("--wait", action="store_true", help="poll GET /generation/{id}/status until done (ignored for type=text, which answers synchronously)")
    p_gen.add_argument("--poll-interval", type=int, default=15, help="seconds between polls, floored at 10 per the docs' rate-limit guidance (default 15)")
    p_gen.add_argument("--poll-timeout", type=int, default=600, help="stop waiting after this many seconds (default 600)")

    p_status = sub.add_parser("status", help="GET /generation/{id}/status [needs VIBE_API_TOKEN]")
    p_status.add_argument("--id", required=True, type=int)
    p_status.add_argument("--wait", action="store_true", help="poll until complete/error instead of a single check")
    p_status.add_argument("--poll-interval", type=int, default=15)
    p_status.add_argument("--poll-timeout", type=int, default=600)

    p_hook = sub.add_parser("webhook-test", help="POST /webhook-test -- send a signed test event to your callback_url, free [needs VIBE_API_TOKEN]")
    p_hook.add_argument("--callback-url", required=True)

    return parser


def main():
    # Windows consoles default to a legacy codepage (e.g. cp1251) that can't
    # render the Cyrillic text and typographic symbols coming back from the
    # API's own descriptions/hints -- force UTF-8 so `check`/`list` don't
    # mojibake or crash on print().
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    parser = build_parser()
    args = parser.parse_args()

    handlers = {
        "list": cmd_list,
        "check": cmd_check,
        "estimate": cmd_estimate,
        "refresh": cmd_refresh,
        "whoami": cmd_whoami,
        "balance": cmd_balance,
        "upload": cmd_upload,
        "generate": cmd_generate,
        "status": cmd_status,
        "webhook-test": cmd_webhook_test,
    }
    # Only the commands that actually validate a request body need the model
    # catalog. `balance` or `status` fetching /capabilities first is a pointless
    # round-trip and an extra way for an unrelated command to fail.
    # VibeApiError is the library-level failure type (see the class docstring:
    # it is not SystemExit precisely so importers like the MCP server survive
    # it). The CLI is the layer that turns it into an exit code.
    try:
        caps = {}
        if args.command in NEEDS_CAPABILITIES or args.refresh:
            caps = fetch_capabilities(force_refresh=args.refresh or args.command == "refresh")
        code = handlers[args.command](args, caps)
    except VibeApiError as e:
        print(f"\n{e}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    sys.exit(code)


if __name__ == "__main__":
    main()
