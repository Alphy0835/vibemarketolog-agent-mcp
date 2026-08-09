#!/usr/bin/env python3
"""
Splits the Agent API docs page (one ~180 KB monolithic page mixing a
prose changelog with the full reference) into per-section Markdown files,
an llms.txt index, an llms-full.txt single-fetch bundle, and a small
static HTML wiki for humans.

Everything here is generated straight from the platform's own published
HTML (raw/agent-api.<date>.html, fetched by fetch_docs.py) -- the content
is never re-authored by hand, so it can't drift from the source of truth.
Re-running this script after a docs update just re-splits the new page.

Why this shape:
  - docs/*.md       one file per h2 section -- an agent (or a person)
                     that needs "how do I upload media" fetches ~1 KB,
                     not the whole 180 KB page.
  - llms.txt         the llms.txt convention (https://llmstxt.org/):
                     a short index an agent reads first, with one-line
                     descriptions and links, to decide what to fetch next.
  - llms-full.txt    everything concatenated, clean Markdown -- for
                     agents that do want it all in one shot, without the
                     nav/CSS/JS chrome of the HTML page.
  - site/*.html      the same split content, rendered as a small static
                     wiki with a shared sidebar, for humans who want to
                     browse rather than fetch.

Usage:
    python tools/fetch_docs.py          # snapshot the live page
    python tools/build_docs.py          # build from the newest raw/*.html
    python tools/build_docs.py --html raw/agent-api.2026-08-08.html
"""
import argparse
import glob
import hashlib
import html as html_mod
import json
import os
import re
import sys
from html.parser import HTMLParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import docsearch  # noqa: E402 -- shared tokenizer, see its module docstring

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "raw")
DOCS_DIR = os.path.join(ROOT, "docs")
SITE_DIR = os.path.join(ROOT, "site")

SOURCE_PAGE = "https://lk.vibemarketolog.ru/docs/agent-api"

VOID_TAGS = {"br", "hr", "img", "input", "meta", "link"}
SKIP_TAGS = {"script", "style", "svg", "button"}
FLATTEN_TAGS = {"div", "section", "article", "details"}


def file_digest(path):
    """SHA-256 of a text file's content, with line endings normalized first.

    Every generated file is written with an explicit LF newline, but git's
    autocrlf turns them into CRLF in a Windows working tree on checkout.
    Hashing raw bytes would then make MANIFEST.json platform-dependent: a
    manifest built on Windows fails verification on Linux CI, and the reverse.
    That is what happened the first time this ran in CI. The manifest exists to
    catch hand-edits, not to notice which OS produced the build.
    """
    with open(path, "rb") as f:
        content = f.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


# --------------------------------------------------------------------------
# 1. A minimal HTML -> tree parser (stdlib only)
# --------------------------------------------------------------------------

class Node:
    __slots__ = ("tag", "attrs", "children")

    def __init__(self, tag, attrs=None):
        self.tag = tag
        self.attrs = dict(attrs or [])
        self.children = []


class DOMBuilder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs)
        self.stack[-1].children.append(node)
        if tag not in VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(Node(tag, attrs))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        if self.stack[-1].tag not in SKIP_TAGS:
            self.stack[-1].children.append(data)


def find_first(node, tag):
    if node.tag == tag:
        return node
    for c in node.children:
        if isinstance(c, Node):
            found = find_first(c, tag)
            if found:
                return found
    return None


def find_all(node, tag):
    out = []
    if node.tag == tag:
        out.append(node)
    for c in node.children:
        if isinstance(c, Node):
            out.extend(find_all(c, tag))
    return out


# --------------------------------------------------------------------------
# 2. HTML tree -> a small block-level IR, then IR -> Markdown
# --------------------------------------------------------------------------

def inline_md(node):
    if isinstance(node, str):
        return node
    if node.tag == "br":
        return "  \n"
    inner = "".join(inline_md(c) for c in node.children)
    if node.tag in ("strong", "b"):
        return f"**{inner}**"
    if node.tag in ("em", "i"):
        return f"*{inner}*"
    if node.tag == "code":
        return f"`{inner}`"
    if node.tag == "a":
        href = node.attrs.get("href", "")
        return f"[{inner}]({href})" if href else inner
    return inner


def text_only(node):
    if isinstance(node, str):
        return node
    return "".join(text_only(c) for c in node.children)


def code_lang(pre_node):
    code_node = pre_node
    for c in pre_node.children:
        if isinstance(c, Node) and c.tag == "code":
            code_node = c
            break
    m = re.search(r"language-(\S+)", code_node.attrs.get("class", ""))
    return m.group(1) if m else ""


def blocks_from(nodes):
    """Flat list of sibling Nodes/strings -> a flat block-level IR list."""
    blocks = []
    for n in nodes:
        if isinstance(n, str):
            continue  # stray whitespace between block tags
        if n.tag in ("h1", "h2", "h3", "h4"):
            blocks.append(("h", int(n.tag[1]), text_only(n).strip()))
        elif n.tag == "p":
            txt = inline_md(n).strip()
            if txt:
                blocks.append(("p", txt))
        elif n.tag in ("ul", "ol"):
            items = [inline_md(c).strip() for c in n.children if isinstance(c, Node) and c.tag == "li"]
            blocks.append(("list", n.tag, items))
        elif n.tag == "pre":
            blocks.append(("code", code_lang(n), text_only(n).rstrip("\n")))
        elif n.tag == "table":
            thead, tbody = find_first(n, "thead"), find_first(n, "tbody")
            headers, rows = [], []
            if thead:
                for tr in find_all(thead, "tr"):
                    headers = [inline_md(c).strip() for c in tr.children if isinstance(c, Node) and c.tag in ("th", "td")]
                    break
            if tbody:
                for tr in find_all(tbody, "tr"):
                    rows.append([inline_md(c).strip().replace("\n", " ") for c in tr.children if isinstance(c, Node) and c.tag in ("th", "td")])
            blocks.append(("table", headers, rows))
        elif n.tag == "blockquote":
            blocks.append(("quote", blocks_from(n.children)))
        elif n.tag == "hr":
            blocks.append(("hr",))
        elif n.tag in FLATTEN_TAGS:
            blocks.extend(blocks_from(n.children))
        # else: nav/summary/svg/button/etc. chrome -- dropped intentionally
    return blocks


def shift_headings(blocks, delta):
    out = []
    for b in blocks:
        if b[0] == "h":
            out.append(("h", max(1, b[1] + delta), b[2]))
        elif b[0] == "quote":
            out.append(("quote", shift_headings(b[1], delta)))
        else:
            out.append(b)
    return out


def render_md(blocks):
    out = []
    for b in blocks:
        kind = b[0]
        if kind == "h":
            out.append(f"{'#' * b[1]} {b[2]}\n")
        elif kind == "p":
            out.append(b[1] + "\n")
        elif kind == "list":
            _, tag, items = b
            for i, item in enumerate(items):
                marker = f"{i + 1}." if tag == "ol" else "-"
                out.append(f"{marker} {item}")
            out.append("")
        elif kind == "code":
            _, lang, code = b
            out.append(f"```{lang}\n{code}\n```\n")
        elif kind == "table":
            _, headers, rows = b
            esc = lambda cells: [c.replace("|", "\\|") for c in cells]
            if headers:
                out.append("| " + " | ".join(esc(headers)) + " |")
                out.append("| " + " | ".join("---" for _ in headers) + " |")
            for row in rows:
                out.append("| " + " | ".join(esc(row)) + " |")
            out.append("")
        elif kind == "quote":
            inner = render_md(b[1]).rstrip("\n")
            out.extend((("> " + line) if line else ">") for line in inner.split("\n"))
            out.append("")
        elif kind == "hr":
            out.append("---\n")
    return "\n".join(out).strip() + "\n"


# --------------------------------------------------------------------------
# 3. Split into sections at each top-level h2
# --------------------------------------------------------------------------

def slugify(text):
    text = text.lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    text = re.sub(r"[\s_]+", "-", text).strip("-")
    return text or "section"


def split_sections(blocks):
    """Returns (intro_blocks, [(title, section_blocks), ...])."""
    # Drop the in-page "Содержание" (table of contents) block -- we
    # regenerate our own index (llms.txt) instead of keeping a stale one.
    cleaned = []
    skipping = False
    for b in blocks:
        if b[0] == "h" and b[1] == 2 and b[2] == "Содержание":
            skipping = True
            continue
        if skipping and b[0] == "h" and b[1] == 2:
            skipping = False
        if skipping:
            continue
        cleaned.append(b)

    sections = []
    current_title, current_blocks = None, []
    intro = []
    for b in cleaned:
        if b[0] == "h" and b[1] == 2:
            if current_title is None:
                intro = current_blocks
            else:
                sections.append((current_title, current_blocks))
            current_title, current_blocks = b[2], [b]
        else:
            current_blocks.append(b)
    if current_title is not None:
        sections.append((current_title, current_blocks))
    return intro, sections


# --------------------------------------------------------------------------
# 4. A tiny Markdown -> HTML renderer for our own generated subset
#    (headers, paragraphs, lists, fenced code, tables, blockquotes,
#    **bold** *em* `code` [text](url)) -- not a general-purpose parser.
# --------------------------------------------------------------------------

def inline_html(text):
    text = html_mod.escape(text)
    text = re.sub(r"\[([^\]]*)\]\(([^)]*)\)", lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
    return text


def md_to_html(md_text):
    lines = md_text.split("\n")
    out, i, n = [], 0, len(lines)
    in_list = None
    while i < n:
        line = lines[i]

        if in_list and not re.match(r"^\s*([-*]|\d+\.)\s", line):
            out.append(f"</{in_list}>")
            in_list = None

        if line.startswith("```"):
            lang = line[3:].strip()
            code_lines = []
            i += 1
            while i < n and not lines[i].startswith("```"):
                code_lines.append(lines[i])
                i += 1
            cls = f' class="language-{lang}"' if lang else ""
            out.append(f"<pre><code{cls}>{html_mod.escape(chr(10).join(code_lines))}</code></pre>")
            i += 1
            continue

        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            slug = slugify(m.group(2))
            out.append(f'<h{level} id="{slug}">{inline_html(m.group(2))}</h{level}>')
            i += 1
            continue

        if line.startswith(">"):
            quote_lines = []
            while i < n and lines[i].startswith(">"):
                quote_lines.append(lines[i][1:].lstrip())
                i += 1
            out.append("<blockquote>" + md_to_html("\n".join(quote_lines)) + "</blockquote>")
            continue

        if line.startswith("|"):
            table_lines = []
            while i < n and lines[i].startswith("|"):
                table_lines.append(lines[i])
                i += 1

            def split_row(l):
                cells = re.split(r"(?<!\\)\|", l.strip("|"))
                return [c.strip().replace("\\|", "|") for c in cells]

            rows = [split_row(l) for l in table_lines]
            header, body = rows[0], rows[2:] if len(rows) > 1 else []
            out.append("<table><thead><tr>" + "".join(f"<th>{inline_html(c)}</th>" for c in header) + "</tr></thead><tbody>")
            for row in body:
                out.append("<tr>" + "".join(f"<td>{inline_html(c)}</td>" for c in row) + "</tr>")
            out.append("</tbody></table>")
            continue

        lm = re.match(r"^\s*([-*]|\d+\.)\s+(.*)$", line)
        if lm:
            tag = "ol" if lm.group(1)[0].isdigit() else "ul"
            if in_list != tag:
                if in_list:
                    out.append(f"</{in_list}>")
                out.append(f"<{tag}>")
                in_list = tag
            out.append(f"<li>{inline_html(lm.group(2))}</li>")
            i += 1
            continue

        if line.strip() == "---":
            out.append("<hr>")
            i += 1
            continue

        if line.strip():
            out.append(f"<p>{inline_html(line.strip())}</p>")
        i += 1

    if in_list:
        out.append(f"</{in_list}>")
    return "\n".join(out)


SITE_CSS = """
:root {
  --bg: #f7f6f3; --panel: #ffffff; --text: #1f2328; --muted: #5b6470;
  --border: #e4e0d8; --accent: #715a3a; --code-bg: #f1efe9; --link: #6b4f2a;
}
@media (prefers-color-scheme: dark) {
  :root { --bg: #17181b; --panel: #1e2024; --text: #e7e3da; --muted: #9aa0a6;
    --border: #33352f; --accent: #cbb489; --code-bg: #24261f; --link: #d9c294; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 15px/1.6 -apple-system, Segoe UI, Roboto, sans-serif; }
.layout { display: flex; min-height: 100vh; max-width: 1100px; margin: 0 auto; }
nav.sidebar { width: 260px; flex-shrink: 0; padding: 24px 16px; border-right: 1px solid var(--border);
  position: sticky; top: 0; align-self: flex-start; height: 100vh; overflow-y: auto; }
nav.sidebar a { display: block; padding: 6px 8px; border-radius: 6px; color: var(--muted);
  text-decoration: none; font-size: 13.5px; }
nav.sidebar a:hover { background: var(--code-bg); color: var(--text); }
nav.sidebar a.active { background: var(--code-bg); color: var(--accent); font-weight: 600; }
nav.sidebar .brand { font-weight: 700; color: var(--text); margin-bottom: 16px; display: block; }
main { flex: 1; padding: 32px 40px; max-width: 760px; }
h1, h2, h3, h4 { line-height: 1.3; }
h1 { font-size: 26px; } h2 { font-size: 20px; border-bottom: 1px solid var(--border); padding-bottom: 6px; margin-top: 40px; }
h3 { font-size: 16px; color: var(--accent); }
a { color: var(--link); }
code { background: var(--code-bg); padding: 1px 5px; border-radius: 4px; font-size: 0.9em;
  font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
pre { background: var(--code-bg); border: 1px solid var(--border); border-radius: 8px;
  padding: 14px 16px; overflow-x: auto; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13.5px; }
th, td { border: 1px solid var(--border); padding: 6px 10px; text-align: left; vertical-align: top; }
th { background: var(--code-bg); }
blockquote { border-left: 3px solid var(--border); margin: 12px 0; padding: 2px 16px; color: var(--muted); }
.badge { display: inline-block; font-size: 12px; color: var(--muted); border: 1px solid var(--border);
  border-radius: 999px; padding: 2px 10px; margin-bottom: 8px; }
"""


def page_html(title, sidebar_html, body_html):
    return f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html_mod.escape(title)} · Agent API wiki</title>
<style>{SITE_CSS}</style>
</head>
<body>
<div class="layout">
<nav class="sidebar">{sidebar_html}</nav>
<main>{body_html}</main>
</div>
</body>
</html>
"""


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def latest_raw_html():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "agent-api.*.html")))
    if not files:
        raise SystemExit("No snapshot in raw/ -- run tools/fetch_docs.py first.")
    return files[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", default=None, help="path to a raw snapshot; defaults to the newest in raw/")
    args = ap.parse_args()

    src = args.html or latest_raw_html()
    with open(src, encoding="utf-8") as f:
        raw = f.read()

    dom = DOMBuilder()
    dom.feed(raw)
    main_node = find_first(dom.root, "main")
    if main_node is None:
        raise SystemExit(f"Could not find <main> in {src} -- page structure may have changed.")

    all_blocks = blocks_from(main_node.children)
    intro_blocks, sections = split_sections(all_blocks)

    os.makedirs(DOCS_DIR, exist_ok=True)
    os.makedirs(SITE_DIR, exist_ok=True)

    stamp = re.search(r"agent-api\.([\d-]+)\.html", src).group(1)

    # ---- per-section markdown ----
    written = []
    section_md = {}
    for idx, (title, blocks) in enumerate(sections, start=1):
        shifted = shift_headings(blocks, -1)  # its own h2 becomes this file's h1
        slug = slugify(title)
        fname = f"{idx:02d}-{slug}.md"
        md = render_md(shifted)
        one_liner = ""
        for b in shifted:
            if b[0] == "p":
                one_liner = re.sub(r"[*`]", "", b[1])[:140]
                break
        with open(os.path.join(DOCS_DIR, fname), "w", encoding="utf-8", newline="\n") as f:
            f.write(f"<!-- generated by tools/build_docs.py from {SOURCE_PAGE}, snapshot {stamp}. Do not hand-edit; re-run the build instead. -->\n\n")
            f.write(md)
        written.append((title, slug, fname, one_liner))
        section_md[slug] = md

    # ---- search index (docs/index.json) + endpoint table (docs/endpoints.json) ----
    # Precomputed once at build time so a lookup tool (see tools/mcp_server.py)
    # never has to re-read/re-parse the full doc corpus per query -- it loads
    # this small JSON once and matches against it in memory.
    #
    # `terms` is the whole section body, stemmed and counted. Indexing only the
    # title and the first paragraph (the earlier shape) meant a question like
    # "какой лимит на баланс" found nothing at all, because the word only ever
    # appears in body prose -- the index was a table of contents pretending to
    # be a search index. Tokenization lives in docsearch.py and is shared with
    # the query side, so index and query can never disagree.
    # docs/synonyms.json is the single hand-maintained input (see its _readme).
    # A key that no longer matches a section id means the docs were restructured
    # underneath it -- that is a build failure, not something to skip quietly.
    synonyms_path = os.path.join(DOCS_DIR, "synonyms.json")
    synonyms = {}
    if os.path.exists(synonyms_path):
        with open(synonyms_path, encoding="utf-8") as f:
            synonyms = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    known_slugs = {slug for _, slug, _, _ in written}
    orphan_synonyms = sorted(set(synonyms) - known_slugs)

    index_sections = []
    for title, slug, fname, one_liner in written:
        md = section_md[slug]
        # strip fenced ``` blocks first -- a naive `code` regex over the raw
        # text mistakes the 3rd backtick of an opening fence for an inline
        # code span's opening tick and swallows the whole block as one match.
        code_free_md = re.sub(r"```.*?```", "", md, flags=re.S)
        code_spans = sorted(set(m for m in re.findall(r"`([^`\n]+)`", code_free_md) if len(m) <= 60))
        keywords = sorted(set(
            docsearch.tokenize(title) + docsearch.tokenize(one_liner) + [c.lower() for c in code_spans]
        ))
        index_sections.append({
            "id": slug,
            "title": title,
            "file": f"docs/{fname}",
            "summary": one_liner,
            "keywords": keywords,
            "code_refs": code_spans[:40],
            "synonyms": synonyms.get(slug, []),
            "terms": docsearch.term_counts(md),
        })
    with open(os.path.join(DOCS_DIR, "index.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"generated_from": SOURCE_PAGE, "snapshot": stamp, "sections": index_sections}, f, ensure_ascii=False, indent=2)

    # The endpoint table used to be located by an exact section-title match on
    # "Endpoint reference" and exact Russian column names. Both are the
    # platform's wording, not a contract: rename either and endpoints.json
    # silently becomes [] while find_endpoint keeps answering "not found".
    # Match on table *shape* instead -- any table with a method-ish column and
    # a url-ish column -- and let the sanity check at the end of this function
    # fail the build if that still finds nothing.
    METHOD_COLS = ("метод", "method")
    PATH_COLS = ("url", "путь", "path", "endpoint", "эндпоинт")
    DESC_COLS = ("описание", "description", "что делает", "назначение")

    def pick_col(headers, candidates):
        for i, h in enumerate(headers):
            if h.strip().lower() in candidates:
                return i
        return None

    endpoints = []
    seen_paths = set()
    for title, blocks in sections:
        for b in blocks:
            if b[0] != "table":
                continue
            _, headers, rows = b
            i_method, i_path = pick_col(headers, METHOD_COLS), pick_col(headers, PATH_COLS)
            if i_method is None or i_path is None:
                continue
            i_desc = pick_col(headers, DESC_COLS)
            for row in rows:
                def cell(i, default=""):
                    return row[i] if i is not None and i < len(row) else default
                path = re.sub(r"[`\\]", "", cell(i_path)).strip()
                method = cell(i_method).strip().upper()
                if not path or not method:
                    continue
                key = (method, path)
                if key in seen_paths:
                    continue
                seen_paths.add(key)
                endpoints.append({
                    "method": method,
                    "path": path,
                    "description": re.sub(r"[`\\]", "", cell(i_desc)).strip(),
                    "section": slugify(title),
                })
    with open(os.path.join(DOCS_DIR, "endpoints.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(endpoints, f, ensure_ascii=False, indent=2)

    # ---- llms.txt (index) ----
    intro_md = render_md(shift_headings(intro_blocks, -1)) if intro_blocks else ""
    intro_summary = ""
    for b in intro_blocks:
        if b[0] == "p":
            intro_summary = re.sub(r"[*`]", "", b[1])
            break

    llms_lines = ["# Agent API — VibeMarketolog\n"]
    if intro_summary:
        llms_lines.append(f"> {intro_summary}\n")
    llms_lines.append(f"Source: {SOURCE_PAGE} (split {stamp}). Machine-readable catalog: `GET /capabilities` (no auth).\n")
    llms_lines.append("## Docs\n")
    for title, slug, fname, one_liner in written:
        desc = f": {one_liner}" if one_liner else ""
        llms_lines.append(f"- [{title}](docs/{fname}){desc}")
    with open(os.path.join(ROOT, "llms.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(llms_lines) + "\n")

    # ---- llms-full.txt (everything, one clean file) ----
    with open(os.path.join(ROOT, "llms-full.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Agent API — VibeMarketolog (full reference, split {stamp})\n\n")
        f.write(f"Source: {SOURCE_PAGE}\n\n")
        if intro_md:
            f.write(intro_md + "\n")
        for title, slug, fname, one_liner in written:
            with open(os.path.join(DOCS_DIR, fname), encoding="utf-8") as sf:
                body = sf.read().split("-->\n\n", 1)[-1]
            f.write(f"\n---\n\n{body}\n")

    # ---- static site ----
    nav_items = "\n".join(
        f'<a href="{slug}.html">{html_mod.escape(title)}</a>' for title, slug, fname, one_liner in written
    )
    sidebar_shell = f'<a class="brand" href="index.html">Agent API — вики</a>{nav_items}'

    index_body = md_to_html(intro_md) if intro_md else "<h1>Agent API — VibeMarketolog</h1>"
    index_body += '<p class="badge">Сгенерировано из ' + html_mod.escape(SOURCE_PAGE) + f", снимок {stamp}</p>"
    index_body += "<h2>Разделы</h2><ul>" + "".join(
        f'<li><a href="{slug}.html">{html_mod.escape(title)}</a></li>' for title, slug, fname, _ in written
    ) + "</ul>"
    with open(os.path.join(SITE_DIR, "index.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write(page_html("Agent API", sidebar_shell, index_body))

    for title, slug, fname, one_liner in written:
        with open(os.path.join(DOCS_DIR, fname), encoding="utf-8") as sf:
            body_md = sf.read().split("-->\n\n", 1)[-1]
        page_sidebar = sidebar_shell.replace(f'href="{slug}.html"', f'href="{slug}.html" class="active"')
        with open(os.path.join(SITE_DIR, f"{slug}.html"), "w", encoding="utf-8", newline="\n") as f:
            f.write(page_html(title, page_sidebar, md_to_html(body_md)))

    # ---- corpus manifest ----
    # A content hash of every generated doc file. Two things use it: CI, to tell
    # "the platform edited the docs" apart from "someone hand-edited a generated
    # file", and tools/check_sync.py, to tell whether the vibemarketolog-docs
    # distribution is still the same corpus this repo builds from.
    manifest = {}
    for _, _, fname, _ in written:
        manifest[f"docs/{fname}"] = file_digest(os.path.join(DOCS_DIR, fname))
    corpus_hash = hashlib.sha256("".join(f"{k}:{v}" for k, v in sorted(manifest.items())).encode()).hexdigest()
    with open(os.path.join(DOCS_DIR, "MANIFEST.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"snapshot": stamp, "source": SOURCE_PAGE, "corpus_sha256": corpus_hash, "files": manifest}, f, ensure_ascii=False, indent=2)

    # ---- sanity checks ----
    # Everything above parses HTML the platform controls and can restyle without
    # telling anyone. Silently shipping an empty index is worse than a red build:
    # the tools keep answering, just with nothing in them.
    problems = []
    if len(written) < 10:
        problems.append(f"only {len(written)} sections parsed (expected >= 10) -- the page structure likely changed")
    if len(endpoints) < 5:
        problems.append(f"only {len(endpoints)} endpoints parsed (expected >= 5) -- the endpoint table's shape likely changed")
    thin = [s["id"] for s in index_sections if len(s["terms"]) < 5]
    if thin:
        problems.append(f"sections with a near-empty search index: {', '.join(thin)}")
    if orphan_synonyms:
        problems.append(
            "docs/synonyms.json has keys that are no longer section ids: "
            + ", ".join(orphan_synonyms)
            + " -- the docs were restructured; re-point or drop those entries"
        )
    if problems:
        print("\nBUILD SANITY CHECK FAILED:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        print("\nGenerated files were written anyway so you can inspect them, "
              "but do not commit this build until the cause is understood.", file=sys.stderr)

    print(f"Source: {src}")
    print(f"Sections: {len(sections)}")
    print(f"Wrote {len(written)} files to {DOCS_DIR}")
    print(f"Wrote llms.txt, llms-full.txt")
    print(f"Wrote docs/index.json ({len(index_sections)} sections) and docs/endpoints.json ({len(endpoints)} endpoints)")
    print(f"Wrote docs/MANIFEST.json (corpus {corpus_hash[:12]}...)")
    print(f"Wrote static site to {SITE_DIR} ({len(written) + 1} pages)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main() or 0)
