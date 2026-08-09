# vibemarketolog-agent-mcp

An MCP (Model Context Protocol) server, docs toolkit, and pre-flight
request validator for the [VibeMarketolog](https://vibemarketolog.ru)
Agent API (`lk.vibemarketolog.ru/docs/agent-api`) — a Russian
multi-model generation platform (image / video / voice / music / text,
170+ models) that exposes a REST + MCP API for autonomous agents.

> **Unofficial, community project.** Not affiliated with or endorsed
> by VibeMarketolog. Docs search, `describe_model`, and `check_request`
> work with no account at all, against the platform's public,
> unauthenticated surface (the docs page and the open `list_capabilities`
> MCP tool). Everything that calls the authenticated API — balance,
> upload, running a real generation, webhooks — needs your own API
> token; see [Full functionality](#full-functionality-needs-your-own-token) below.

The underlying API documentation is in Russian (the platform's native
market); this README and all tooling are in English.

## Why this exists

The platform's Agent API documentation is a single ~150 KB HTML page
mixing a changelog, auth, MCP setup, endpoint reference, and the full
parameter schema of 40+ models. An agent that needs one fact — "what
field does image-to-video need on this model?" — ends up reading (and
paying tokens for) the whole page. The API's own docs call out a
specific, expensive consequence of this: sending the wrong field name
to a model doesn't error, it silently runs in the wrong mode and still
bills.

This repo turns the same published content into something an agent (or
a person) can query directly instead of reading linearly:

| Component | What it does |
| --- | --- |
| [`tools/mcp_server.py`](tools/mcp_server.py) | MCP server exposing docs search/fetch and request validation as tools |
| [`tools/build_docs.py`](tools/build_docs.py) | Splits the monolithic docs page into per-section Markdown + a search index |
| [`preflight.py`](preflight.py) | Standalone CLI: validates a `/generate` request locally before any spend, and — with your own token — can run it for real, upload files, poll status, and check balance |

All three are stdlib-only Python — no `pip install`, no `npx`, nothing
to download at first run.

## Quick start

```bash
git clone https://github.com/Alphy0835/vibemarketolog-agent-mcp
cd vibemarketolog-agent-mcp
python tools/mcp_server.py
```

That's the whole install. Requires Python 3.8+, nothing else.

## Connecting an MCP client

### Claude Code

A `.mcp.json` is committed at the repo root and is auto-discovered when
you open the project — Claude Code will prompt once to approve the
server.

```json
{
  "mcpServers": {
    "vibemarketolog-agent-docs": {
      "command": "python",
      "args": ["tools/mcp_server.py"]
    }
  }
}
```

### Cursor

Same shape, committed at `.cursor/mcp.json` — auto-discovered the same
way.

### Claude Desktop

Claude Desktop's config lives outside the project
(`%APPDATA%\Claude\claude_desktop_config.json` on Windows,
`~/Library/Application Support/Claude/claude_desktop_config.json` on
macOS), so the path must be absolute:

```json
{
  "mcpServers": {
    "vibemarketolog-agent-docs": {
      "command": "python",
      "args": ["/absolute/path/to/vibemarketolog-agent-mcp/tools/mcp_server.py"]
    }
  }
}
```

On macOS/Linux, if `python` doesn't resolve to Python 3, use `"python3"`
instead — in all three configs above.

## Available tools

Docs and validation — no account needed:

| Tool | Purpose |
| --- | --- |
| `list_sections` | Table of contents: id / title / one-line summary for all 19 doc sections |
| `search_docs` | Keyword search over a precomputed index — matches section titles and known method/param/model names |
| `fetch_doc` | Full Markdown of one section, by id |
| `find_endpoint` | Structured lookup over the REST endpoint table (method + path + description) |
| `describe_model` | Live parameter schema for one model, straight from `GET /capabilities` (no auth), plus a pointer to the relevant doc section |
| `check_request` | Validates a planned `/generate` request against the model's schema before sending it |

Authenticated — read `VIBE_API_TOKEN` from the server's own environment (see [Full functionality](#full-functionality-needs-your-own-token)):

| Tool | Purpose |
| --- | --- |
| `get_account_info` | `GET /me` + `GET /balance` — limits, spend today, current balance. Cached 30s in the server process (invalidated immediately after any `execute_generation` call) so a client that checks balance before every decision doesn't double the request volume for no reason |
| `upload_media` | `POST /upload-media` — local file → stable platform URL |
| `execute_generation` | `POST /generate` for real. Gated on `confirm: true` — the model is expected to show the human the price first (via `describe_model`/`check_request`) and only pass `confirm: true` after explicit approval, since this spends real balance and can't be undone. `strict` defaults to `true` |
| `check_generation_status` | `GET /generation/{id}/status` — one point-in-time check, not a blocking wait. The server enforces a 10s floor between polls per `generation_id` and returns a `retry_after` error if called sooner, instead of just asking the calling client nicely not to — an external MCP client can't be trusted to self-rate-limit |
| `webhook_test` | `POST /webhook-test` — free signed test event, to check your receiver without a paid generation |

`search_docs` and `find_endpoint` run against `docs/index.json` and
`docs/endpoints.json`, both precomputed at build time — the server
loads them once at startup, so a lookup is an in-memory scan, not a
re-parse of the doc corpus on every call.

`check_request` calls the same validation function as the `preflight.py`
CLI (see below) — the two never drift into different logic.

### Example

```json
{"name": "check_request", "arguments": {
  "type": "video", "model": "minimax-h3",
  "params": {"image_input": "https://example.com/1.jpg"}
}}
```

```json
{
  "ok": false,
  "errors": [
    "missing required field 'prompt'",
    "field 'image_input' is not part of the 'minimax-h3' schema (known fields: aspect_ratio, duration, h3_mode, prompt, reference_audio_urls, reference_image_urls, reference_video_urls) -- likely sent for the wrong model/type; it will be silently ignored, not rejected, and you will still be billed"
  ],
  "warnings": [],
  "hint": "h3_mode=image needs reference_image_urls (1st = opening frame, 2nd = closing frame)..."
}
```

That's the platform's own documented #1 agent mistake — `image_input`
is an image-model field; sending it to a video model doesn't error
server-side, it silently runs text-to-video and still bills. Caught
here for free, before any request leaves the machine.

## Standalone CLI (`preflight.py`)

Works independently of the MCP server, no account needed for
validation:

```bash
python preflight.py list --type video
python preflight.py check --type video --model minimax-h3 \
  --params '{"prompt":"a coffee cup on a table","h3_mode":"image","reference_image_urls":["https://x/1.jpg","https://x/2.jpg"]}'
```

Fetches `GET /capabilities` through the open (no-token) MCP tool
`list_capabilities`, caches it for 24h, and validates required fields,
enum values, length/array limits, and mutually-exclusive field groups
locally.

## Full functionality (needs your own token)

Everything above only ever reads public documentation and a public,
no-auth schema endpoint. To actually drive the platform — check
balance, upload files, run a real generation, receive webhooks — you
need your own API key:

1. Register at [vibemarketolog.ru](https://vibemarketolog.ru).
2. `lk.vibemarketolog.ru/#agent` → **«API-ключи»** → create a key. It's
   shown once — save it. A `webhook_secret` is issued alongside it
   (also shown once), used only to verify webhook signatures.
3. Export both as environment variables — **never commit them to a
   file, `.env` or otherwise; this repo's tooling only ever reads them
   from the process environment**:

   ```bash
   export VIBE_API_TOKEN=oc_...
   export VIBE_WEBHOOK_SECRET=...   # optional, only needed to verify webhook signatures
   ```

```bash
python preflight.py whoami                                  # GET /me
python preflight.py balance                                 # GET /balance
python preflight.py upload --file ./seed.png                # POST /upload-media -> stable URL

python preflight.py estimate --type image --model z-image \
  --params '{"prompt":"coffee shop banner"}'                 # free server-side dry-run

python preflight.py generate --type image --model z-image \
  --params '{"prompt":"coffee shop banner"}' --wait            # real POST /generate, THIS SPENDS MONEY

python preflight.py status --id 28956 --wait                 # GET /generation/{id}/status, polls to completion
python preflight.py webhook-test --callback-url https://your-host/webhook
```

`generate` validates locally first and refuses to call the server if
that fails, same as `check`. It asks the platform to reject
unknown/incompatible fields with `HTTP 422` *before* charging instead
of silently ignoring them — **on by default** (matches the platform's
own recommended safety default and `execute_generation`'s MCP default);
pass `--no-strict` if you specifically want fields outside the schema
to be silently ignored instead of rejected. `--wait` polls
`GET /generation/{id}/status`, floored at 10s between polls per the
docs' own rate-limit guidance — poll too fast and repeated failures can
trip `key_cooling_down`.

All authenticated HTTP calls retry on `429`/`503` following the docs'
required schedule (honor `Retry-After` if the server sends one, else
back off 1/2/4/8s, up to 5 attempts), and on plain connection
errors/timeouts with the same backoff. If a call to `POST /generate`
itself still fails after all retries, the error says so explicitly —
the request may or may not have reached the server and been billed, so
don't just retry the same call blindly; check `balance` first.

**Verifying webhook signatures.** `preflight.verify_webhook_signature(secret, raw_body_bytes, signature_header)`
implements the docs' HMAC-SHA256 recipe exactly (verify on raw bytes,
before JSON-parsing). Import it into your own webhook receiver:

```python
from preflight import verify_webhook_signature

if not verify_webhook_signature(os.environ["VIBE_WEBHOOK_SECRET"], request.body, request.headers["X-Vibe-Signature"]):
    return Response(status=401)
```

**Using the authenticated MCP tools from a client.** `VIBE_API_TOKEN`
must reach the *server process*, not a tool argument — set it in your
own shell before launching the client, or add it under `env` in the
client's server config, e.g.:

```json
{
  "mcpServers": {
    "vibemarketolog-agent-docs": {
      "command": "python",
      "args": ["tools/mcp_server.py"],
      "env": { "VIBE_API_TOKEN": "oc_..." }
    }
  }
}
```

`.mcp.json` / `.cursor/mcp.json` in this repo intentionally ship
without an `env` block, on purpose: don't add your token there. Export
`VIBE_API_TOKEN` in the shell you launch the client from instead (the
child process inherits it) — that way it's never in a file `git add`
could pick up. `execute_generation` additionally requires
`confirm: true` on every call, so a client can't spend money through
it by accident.

## Docs toolkit (`tools/build_docs.py`)

Regenerates everything in `docs/`, `site/`, `llms.txt`, and
`llms-full.txt` from a fresh snapshot of the live docs page:

```bash
python tools/fetch_docs.py     # snapshot the live page into raw/
python tools/build_docs.py     # docs/*.md, index.json, endpoints.json, llms.txt, llms-full.txt, site/
```

Output:

- **`docs/*.md`** — one file per section (19 total). The "Upload media"
  section is ~2 KB instead of the ~85 KB full page.
- **`docs/index.json`** / **`docs/endpoints.json`** — the search index
  the MCP server loads at startup.
- **`llms.txt`** — an index following the
  [llms.txt](https://llmstxt.org/) convention: title, blurb, and links
  to every section with a one-line description.
- **`llms-full.txt`** — everything concatenated as clean Markdown, for
  clients that want it all in one fetch without the source page's
  nav/CSS/JS.
- **`site/*.html`** — a small static wiki (shared sidebar, light/dark
  theme, zero build step — `python -m http.server` and open it).

Nothing in `docs/`, `llms.txt`, or `site/` is hand-authored — it's
parsed straight out of the platform's own published HTML with a small
`html.parser`-based converter, so it can't drift from the source.
Re-running the two commands above after a docs update just re-splits
the new page.

## Development

```bash
python -m unittest discover -p "test_*.py" -v
```

37 tests, fully offline and no token required (network-dependent calls
run against a dated `examples/capabilities.sample.json` fixture, or
have `preflight.api_*`/`urllib.request.urlopen` monkeypatched, so
nothing hits the real API):

- `test_preflight.py` — 16 tests covering the validator (the documented
  `image_input` mistake, mutually-exclusive fields, enum and length
  limits), `verify_webhook_signature`, retry-on-connection-error
  behavior in `_http_json`, and the `--strict`/`--no-strict` CLI default.
- `test_mcp_server.py` — 21 tests covering every MCP tool, including
  the authenticated ones failing closed with no `VIBE_API_TOKEN`,
  `execute_generation` refusing to call `/generate` both without
  `confirm: true` and when local validation fails, the 10s poll floor
  on `check_generation_status`, and `get_account_info`'s cache +
  invalidation-on-spend.

## Repository layout

```
preflight.py              CLI validator
test_preflight.py
tools/
  fetch_docs.py            snapshots the live docs page
  build_docs.py            splits it into docs/*.md + index + llms.txt/llms-full.txt + site/
  mcp_server.py            MCP server (stdio, stdlib only)
test_mcp_server.py
docs/                      generated per-section Markdown + index.json + endpoints.json
site/                      generated static wiki
raw/                       dated HTML snapshots the build reads from
examples/                  offline test fixture (capabilities.json snapshot)
.mcp.json, .cursor/mcp.json  client auto-discovery configs
```

## License

MIT — see [LICENSE](LICENSE).
