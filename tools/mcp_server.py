#!/usr/bin/env python3
"""
MCP server exposing the split Agent API docs (search + fetch) and the
preflight validator as tools, over stdio.

Why this exists: an agent that needs one fact ("what field does
image-to-video on minimax-h3 need?") should not have to read the whole
doc corpus, and should not have to re-derive the same client-side
validation logic every project. This server gives Claude Code / Cursor /
Claude Desktop / any MCP client direct tool calls instead:

    list_sections            -- table of contents (id, title, one-liner)
    search_docs              -- keyword search over docs/index.json, returns ids
    fetch_doc                -- full Markdown of one section, by id
    find_endpoint            -- structured method/path/description lookup
    describe_model           -- live schema for one model (GET /capabilities, no auth)
    check_request            -- local pre-flight validation (see preflight.py)
    get_account_info         -- GET /me + /balance                 [needs VIBE_API_TOKEN]
    upload_media             -- POST /upload-media, local file -> stable URL [needs VIBE_API_TOKEN]
    execute_generation       -- POST /generate for real, gated on confirm=true [needs VIBE_API_TOKEN]
    check_generation_status  -- GET /generation/{id}/status, single check    [needs VIBE_API_TOKEN]
    webhook_test             -- POST /webhook-test, free                    [needs VIBE_API_TOKEN]

The first six tools work with no account at all -- they only touch the
committed docs and the platform's open (no-token) capabilities endpoint.
The last five call the authenticated API and read VIBE_API_TOKEN from the
server process's own environment; the token is never an MCP tool argument,
so it can't end up echoed back into a client transcript or a docs answer.

No external dependencies -- implements the MCP stdio JSON-RPC 2.0 framing
(newline-delimited messages) directly against the stdlib. Runs with just:

    python tools/mcp_server.py

See README.md for ready-to-use config snippets (Claude Code, Cursor,
Claude Desktop). docs/index.json and docs/endpoints.json are precomputed
by tools/build_docs.py at build time, so search/lookup never re-parses
the doc corpus per request -- it's loaded once at process start.
"""
import difflib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(ROOT, "docs")

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preflight  # noqa: E402 -- reuses fetch_capabilities()/validate()
import docsearch  # noqa: E402 -- same tokenizer the index was built with

SERVER_NAME = "vibemarketolog-agent-docs"
SERVER_VERSION = "0.3.0"
PROTOCOL_VERSION = "2025-06-18"


def _load_json(name, default):
    path = os.path.join(DOCS_DIR, name)
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


INDEX = _load_json("index.json", {"sections": []})
ENDPOINTS = _load_json("endpoints.json", [])
SECTIONS_BY_ID = {s["id"]: s for s in INDEX.get("sections", [])}

# The corpus is a dated snapshot of a page the platform keeps editing. An agent
# that can't see the date will answer confidently from stale docs, so every
# lookup result carries it -- the model can then decide to double-check against
# the live page instead of trusting a six-month-old split.
SNAPSHOT = INDEX.get("snapshot") or "unknown"
CORPUS_STATS = docsearch.corpus_stats(INDEX.get("sections", []))


# --------------------------------------------------------------------------
# tool implementations -- plain functions, MCP framing is added below
# --------------------------------------------------------------------------

def list_sections():
    return {
        "snapshot": SNAPSHOT,
        "sections": [
            {"id": s["id"], "title": s["title"], "summary": s.get("summary", "")}
            for s in INDEX.get("sections", [])
        ],
    }


def search_docs(query, limit=5):
    results = docsearch.search_sections(INDEX.get("sections", []), query, limit, CORPUS_STATS)
    if not results:
        return {
            "snapshot": SNAPSHOT,
            "results": [],
            "hint": "Nothing matched. Call list_sections for the full table of contents (19 entries, ~1.7k tokens), or retry with a term from the API itself (an endpoint path, a field name, a model id).",
        }
    return {"snapshot": SNAPSHOT, "results": results}


def fetch_doc(doc_id):
    s = SECTIONS_BY_ID.get(doc_id)
    if not s:
        close = difflib.get_close_matches(doc_id or "", list(SECTIONS_BY_ID), n=3, cutoff=0.5)
        msg = f"unknown id '{doc_id}'. Call list_sections or search_docs first."
        if close:
            msg += f" Closest ids: {', '.join(close)}."
        return {"error": msg}
    with open(os.path.join(ROOT, s["file"]), encoding="utf-8") as f:
        content = f.read()
    return {"id": doc_id, "title": s["title"], "file": s["file"], "snapshot": SNAPSHOT, "content": content}


def find_endpoint(query, limit=5):
    hits = docsearch.search_endpoints(ENDPOINTS, query, limit)
    if not hits:
        return {
            "snapshot": SNAPSHOT,
            "results": [],
            "hint": "No endpoint matched. Try a path fragment ('/generate', 'balance'), an HTTP method, or fetch_doc('endpoint-reference') for the whole table.",
        }
    return {"snapshot": SNAPSHOT, "results": hits}


def describe_model(type_, model):
    caps = preflight.fetch_capabilities()
    type_models = caps.get("models", {}).get(type_)
    if type_models is None:
        return {"error": f"unknown type '{type_}'. Known: {', '.join(caps.get('types', []))}"}
    spec = type_models.get(model)
    if spec is None:
        return {"error": f"unknown model '{model}' for type '{type_}'. Available: {', '.join(sorted(type_models))}"}
    hits = search_docs(model, limit=1).get("results", [])
    return {"type": type_, "model": model, "spec": spec, "related_doc": hits[0]["id"] if hits else None}


def check_request(type_, model, params):
    caps = preflight.fetch_capabilities()
    errors, warnings, hint = preflight.validate(caps, type_, model, params or {})
    return {"ok": not errors, "errors": errors, "warnings": warnings, "hint": hint}


def _no_token_error():
    return {"error": "VIBE_API_TOKEN is not set in this server's environment -- this tool needs an authenticated call. Get a key at https://lk.vibemarketolog.ru/#agent -> API-ключи."}


# get_account_info is a natural thing for an agent to call before every spend
# decision; balance only changes because of generations this same server runs
# (or ones started elsewhere on the account), so a short cache avoids hammering
# GET /me + GET /balance on every check. Invalidated immediately after any
# successful execute_generation call, below, so it can't mask a spend that
# just happened in this same session.
ACCOUNT_INFO_CACHE_TTL = 30
_account_info_cache = {"at": 0.0, "data": None}


def get_account_info():
    token = os.environ.get("VIBE_API_TOKEN")
    if not token:
        return _no_token_error()
    now = time.time()
    if _account_info_cache["data"] is not None and now - _account_info_cache["at"] < ACCOUNT_INFO_CACHE_TTL:
        return _account_info_cache["data"]
    data = {"me": preflight.api_whoami(token), "balance": preflight.api_balance(token)}
    _account_info_cache["at"] = now
    _account_info_cache["data"] = data
    return data


def upload_media(path):
    token = os.environ.get("VIBE_API_TOKEN")
    if not token:
        return _no_token_error()
    if not os.path.isfile(path):
        return {"error": f"file not found: {path}"}
    return preflight.api_upload_media(token, path)


def execute_generation(type_, model, params, confirm, strict=True, callback_url=None):
    if not confirm:
        return {
            "error": "confirm must be true to actually spend money. Call describe_model "
            "and check_request first, show the human the model's price and the validated "
            "request, and only pass confirm=true after they explicitly approve it.",
        }
    token = os.environ.get("VIBE_API_TOKEN")
    if not token:
        return _no_token_error()
    caps = preflight.fetch_capabilities()
    errors, warnings, hint = preflight.validate(caps, type_, model, params or {})
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings, "hint": hint, "note": "not sent to /generate -- fix these first"}
    try:
        resp = preflight.api_generate(token, type_, model, params or {}, strict=strict, callback_url=callback_url)
    except preflight.VibeApiError:
        # Even a failed spend attempt can have moved the balance (the call may
        # have been billed before the connection dropped -- see may_have_charged).
        # Dropping the cache means the next get_account_info reports reality.
        _account_info_cache["data"] = None
        raise
    _account_info_cache["data"] = None  # balance just changed -- don't serve a stale cached figure
    return {"ok": True, "response": resp}


# The docs ask agents not to poll GET /generation/{id}/status faster than
# every 10-20s (repeated fast polling can trip key_cooling_down). The CLI's
# poll_generation_status() enforces that in-process, but this tool is a single
# point-in-time check meant to be called by a remote MCP client we don't
# control -- nothing stops that client from calling it in a tight loop. Track
# the last poll per generation_id in this server process and refuse calls
# that come in under the floor, instead of just asking nicely in the docstring.
GENERATION_POLL_MIN_INTERVAL = 10
_last_poll_at = {}


def check_generation_status(generation_id):
    token = os.environ.get("VIBE_API_TOKEN")
    if not token:
        return _no_token_error()
    now = time.time()
    last = _last_poll_at.get(generation_id)
    if last is not None:
        elapsed = now - last
        if elapsed < GENERATION_POLL_MIN_INTERVAL:
            wait = GENERATION_POLL_MIN_INTERVAL - elapsed
            return {
                "error": f"generation {generation_id} was checked {elapsed:.1f}s ago -- "
                         f"the platform asks for at least {GENERATION_POLL_MIN_INTERVAL}s between "
                         f"status polls (faster polling risks key_cooling_down). Wait and call again.",
                "retry_after": round(wait, 1),
            }
    _last_poll_at[generation_id] = now
    return preflight.api_generation_status(token, generation_id)


def webhook_test(callback_url):
    token = os.environ.get("VIBE_API_TOKEN")
    if not token:
        return _no_token_error()
    return preflight.api_webhook_test(token, callback_url)


TOOLS = [
    {
        "name": "list_sections",
        "description": "List every documentation section (id, title, one-line summary) in reading order. Cheap orientation call -- use this or search_docs instead of reading llms-full.txt.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "search_docs",
        "description": "Keyword search over the Agent API docs (auth, MCP, limits, endpoints, video/image/voice/music models, webhooks, errors, FAQ, ...). Matches section titles and known method/param/model names from a precomputed index -- returns section id(s) to pass to fetch_doc instead of reading the whole corpus.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "e.g. 'image_input video', 'webhook signature', 'daily_spend_limit'"},
                "limit": {"type": "integer", "description": "max results, default 5"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_doc",
        "description": "Fetch the full Markdown of one documentation section by id (from search_docs / list_sections).",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "string", "description": "section id, e.g. 'upload-media'"}},
            "required": ["id"],
        },
    },
    {
        "name": "find_endpoint",
        "description": "Structured lookup over the REST endpoint table (method + path + description) for 'what's the endpoint for X' questions -- faster and more precise than search_docs when you already want an HTTP method/path.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "e.g. '/balance', 'upload media', 'generation status'"},
                "limit": {"type": "integer", "description": "max results, default 5"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "describe_model",
        "description": "Full parameter schema (required/optional/enums/limits/mutually_exclusive/hint) for one generation model, from the live GET /capabilities (open, no auth needed), plus a pointer to the most relevant doc section. Call this before building a /generate request.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["image", "video", "voice", "music", "text"]},
                "model": {"type": "string", "description": "e.g. 'minimax-h3', 'z-image'"},
            },
            "required": ["type", "model"],
        },
    },
    {
        "name": "check_request",
        "description": "Validate a planned /generate request against the model's schema before sending it -- catches the documented #1 agent mistake class (e.g. sending image_input to a video model, which silently runs the wrong mode and still bills) and other shape errors, for free, with no network spend.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["image", "video", "voice", "music", "text"]},
                "model": {"type": "string"},
                "params": {"type": "object", "description": "fields you plan to send to POST /generate, excluding type/model"},
            },
            "required": ["type", "model", "params"],
        },
    },
    {
        "name": "get_account_info",
        "description": "GET /me + GET /balance -- token limits, Yandex OAuth status, and current balance in RUB. Needs VIBE_API_TOKEN set in the server's environment; returns an error object (not a protocol error) if it isn't.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "upload_media",
        "description": "POST /upload-media -- upload a local image/video/audio file and get back a stable URL (~7 day validity, on the platform's own domain). Use this instead of a third-party file host: external URLs that block/expire before the platform can fetch them are the documented #1 cause of media_validation_failed. Needs VIBE_API_TOKEN.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "absolute or relative path to a local file"}},
            "required": ["path"],
        },
    },
    {
        "name": "execute_generation",
        "description": "POST /generate for real -- THIS SPENDS THE ACCOUNT'S REAL BALANCE and cannot be undone. Validates locally first (same logic as check_request) and refuses to call the server if that fails. Requires confirm=true; the caller must call describe_model/check_request first, show the human the model's price and the validated request body, and only pass confirm=true after they explicitly approve spending it. Needs VIBE_API_TOKEN.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["image", "video", "voice", "music", "text"]},
                "model": {"type": "string"},
                "params": {"type": "object", "description": "fields to send to POST /generate, excluding type/model"},
                "confirm": {"type": "boolean", "description": "must be true -- set only after explicit human approval of the spend"},
                "strict": {"type": "boolean", "description": "reject unknown/incompatible fields with HTTP 422 before charging instead of silently ignoring them (default true, matches the platform's own recommended safety default)"},
                "callback_url": {"type": "string", "description": "optional webhook URL for the result; must be a public host"},
            },
            "required": ["type", "model", "params", "confirm"],
        },
    },
    {
        "name": "check_generation_status",
        "description": "GET /generation/{id}/status -- a single point-in-time check (pending/processing/complete/error), not a blocking wait. For async types (everything except text), call this again later rather than polling in a tight loop -- calls under 10s apart for the same generation_id are rejected server-side (in this MCP server) with a retry_after hint, matching the platform's own rate-limit guidance. Needs VIBE_API_TOKEN.",
        "inputSchema": {
            "type": "object",
            "properties": {"generation_id": {"type": "integer"}},
            "required": ["generation_id"],
        },
    },
    {
        "name": "webhook_test",
        "description": "POST /webhook-test -- sends a signed test event to your callback_url so you can check your receiver and signature verification without running a real (paid) generation. Free. Needs VIBE_API_TOKEN.",
        "inputSchema": {
            "type": "object",
            "properties": {"callback_url": {"type": "string"}},
            "required": ["callback_url"],
        },
    },
]

DISPATCH = {
    "list_sections": lambda args: list_sections(),
    "search_docs": lambda args: search_docs(args.get("query", ""), args.get("limit", 5)),
    "fetch_doc": lambda args: fetch_doc(args.get("id", "")),
    "find_endpoint": lambda args: find_endpoint(args.get("query", ""), args.get("limit", 5)),
    "describe_model": lambda args: describe_model(args.get("type", ""), args.get("model", "")),
    "check_request": lambda args: check_request(args.get("type", ""), args.get("model", ""), args.get("params", {})),
    "get_account_info": lambda args: get_account_info(),
    "upload_media": lambda args: upload_media(args.get("path", "")),
    "execute_generation": lambda args: execute_generation(
        args.get("type", ""), args.get("model", ""), args.get("params", {}),
        bool(args.get("confirm", False)), strict=bool(args.get("strict", True)),
        callback_url=args.get("callback_url"),
    ),
    "check_generation_status": lambda args: check_generation_status(args.get("generation_id")),
    "webhook_test": lambda args: webhook_test(args.get("callback_url", "")),
}


# --------------------------------------------------------------------------
# MCP stdio JSON-RPC framing -- newline-delimited, one message per line.
# stdout carries protocol messages ONLY; anything diagnostic goes to stderr.
# --------------------------------------------------------------------------

def send(msg):
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle(req):
    if not isinstance(req, dict):
        return
    method = req.get("method")
    req_id = req.get("id")

    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": req.get("params", {}).get("protocolVersion", PROTOCOL_VERSION),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        })
        return

    if req_id is None:
        return  # a notification (initialized, cancelled, ...) never gets a response

    if method == "ping":
        send({"jsonrpc": "2.0", "id": req_id, "result": {}})
        return

    if method == "tools/list":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        return

    if method == "tools/call":
        params = req.get("params", {}) or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        fn = DISPATCH.get(name)
        if fn is None:
            send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool '{name}'"}})
            return
        try:
            result = fn(args)
            is_error = isinstance(result, dict) and "error" in result
        except preflight.VibeApiError as e:
            # A refused or failed API call (401, 402, 422, network) is a normal
            # outcome of a tool, not a reason to take the server down. It goes
            # back as tool content the model can read and act on.
            result, is_error = e.as_dict(), True
        except Exception as e:
            result, is_error = {"error": f"{type(e).__name__}: {e}"}, True
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}],
                "isError": is_error,
            },
        })
        return

    send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method '{method}'"}})


def main():
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    print(
        f"{SERVER_NAME} {SERVER_VERSION}: {len(INDEX.get('sections', []))} doc sections, "
        f"{len(ENDPOINTS)} endpoints, docs snapshot {SNAPSHOT}",
        file=sys.stderr,
    )

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        # Last-resort guard. A stdio MCP server that dies mid-session takes the
        # client's whole connection with it, and the client has no way to tell a
        # crash from a clean shutdown. Nothing reachable from a single request
        # is worth that -- log it and keep serving.
        try:
            handle(req)
        except Exception as e:
            print(f"{SERVER_NAME}: unhandled {type(e).__name__} on {req.get('method')!r}: {e}", file=sys.stderr)
            req_id = req.get("id") if isinstance(req, dict) else None
            if req_id is not None:
                send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": f"Internal error: {type(e).__name__}"}})


if __name__ == "__main__":
    main()
