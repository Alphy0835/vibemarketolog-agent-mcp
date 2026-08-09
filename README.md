# vibemarketolog-agent-mcp

An MCP (Model Context Protocol) server, docs toolkit, and pre-flight
request validator for the [VibeMarketolog](https://vibemarketolog.ru)
Agent API (`lk.vibemarketolog.ru/docs/agent-api`) — a Russian
multi-model generation platform (image / video / voice / music / text,
170+ models) that exposes a REST + MCP API for autonomous agents.

> **Unofficial, community project.** Not affiliated with or endorsed
> by VibeMarketolog. Built entirely against the platform's public,
> unauthenticated surface — the docs page and the open (no-token)
> `list_capabilities` / `get_prices` MCP tools. No account or API key
> is required for anything in this repo except the optional
> server-side dry-run (`estimate`).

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
| [`preflight.py`](preflight.py) | Standalone CLI: validates a `/generate` request locally, before any network call or spend |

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

| Tool | Purpose |
| --- | --- |
| `list_sections` | Table of contents: id / title / one-line summary for all 19 doc sections |
| `search_docs` | Keyword search over a precomputed index — matches section titles and known method/param/model names |
| `fetch_doc` | Full Markdown of one section, by id |
| `find_endpoint` | Structured lookup over the REST endpoint table (method + path + description) |
| `describe_model` | Live parameter schema for one model, straight from `GET /capabilities` (no auth), plus a pointer to the relevant doc section |
| `check_request` | Validates a planned `/generate` request against the model's schema before sending it |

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

# optional server-side dry-run cross-check, needs a token
export VIBE_API_TOKEN=oc_...
python preflight.py estimate --type image --model z-image --params '{"prompt":"coffee shop banner"}'
```

Fetches `GET /capabilities` through the open (no-token) MCP tool
`list_capabilities`, caches it for 24h, and validates required fields,
enum values, length/array limits, and mutually-exclusive field groups
locally.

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

17 tests, fully offline (network-dependent calls run against a dated
`examples/capabilities.sample.json` fixture, monkeypatched in):

- `test_preflight.py` — 8 tests covering the validator, including the
  documented `image_input` mistake, mutually-exclusive fields, enum and
  length limits.
- `test_mcp_server.py` — 9 tests covering every MCP tool.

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
