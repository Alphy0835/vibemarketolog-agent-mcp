#!/usr/bin/env python3
"""
Read the token cost of a Claude Code session out of its own transcript.

The API benchmark (run.py) pays per token, which caps how long a task it can
afford to measure -- and the interesting case is exactly the long one, where
the monolithic docs page has to survive twenty turns of history. A Claude Code
session runs against a subscription instead, so length is free; this script
recovers the same numbers from the transcript Claude Code already writes.

    python examples/benchmark/session_tokens.py --list
    python examples/benchmark/session_tokens.py <session.jsonl>
    python examples/benchmark/session_tokens.py naive.jsonl mcp.jsonl --compare

Transcripts live in ~/.claude/projects/<slug>/<session-id>.jsonl, one JSON
object per line. Every assistant message carries the API's own `usage`, so
these are measured figures, not estimates -- the same source run.py reads.

Two numbers, because with prompt caching they diverge and only reporting one
is how you get a misleading table:

  context  = input + cache_creation + cache_read
             every token the model actually had to process. This is what
             fills the context window, and running out of window is the
             failure mode a long task hits first.
  billable = input + cache_creation + cache_read/10
             cache reads are ~10x cheaper, so this tracks cost. Claude Code
             caches the system prompt and early turns hard, which means a
             large docs page loaded once looks far cheaper here than in
             run.py, where nothing was cached. Same trajectory, different
             price -- worth knowing before quoting a ratio.
"""
import argparse
import json
import os
import sys
from collections import Counter

CACHE_READ_DISCOUNT = 10


def transcript_dir():
    return os.path.join(os.path.expanduser("~"), ".claude", "projects")


def find_sessions(limit=20):
    """Newest transcripts first, so `--list` shows the runs you just did."""
    root = transcript_dir()
    found = []
    for dirpath, _, files in os.walk(root):
        for name in files:
            if name.endswith(".jsonl"):
                path = os.path.join(dirpath, name)
                try:
                    found.append((os.path.getmtime(path), path))
                except OSError:
                    continue
    found.sort(reverse=True)
    return found[:limit]


def read_session(path):
    """Sum usage across every assistant message, and count tool calls by name."""
    totals = Counter()
    tools = Counter()
    turns = 0
    models = Counter()
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue  # a partially written last line is normal on a live session
        msg = rec.get("message")
        if not isinstance(msg, dict):
            continue
        usage = msg.get("usage")
        if isinstance(usage, dict):
            turns += 1
            if msg.get("model"):
                models[msg["model"]] += 1
            for key in ("input_tokens", "cache_creation_input_tokens",
                        "cache_read_input_tokens", "output_tokens"):
                value = usage.get(key)
                if isinstance(value, int):
                    totals[key] += value
        for block in msg.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                tools[block.get("name", "?")] += 1

    context = (totals["input_tokens"] + totals["cache_creation_input_tokens"]
               + totals["cache_read_input_tokens"])
    billable = (totals["input_tokens"] + totals["cache_creation_input_tokens"]
                + totals["cache_read_input_tokens"] / CACHE_READ_DISCOUNT)
    return {
        "path": path,
        "turns": turns,
        "model": models.most_common(1)[0][0] if models else "unknown",
        "input": totals["input_tokens"],
        "cache_creation": totals["cache_creation_input_tokens"],
        "cache_read": totals["cache_read_input_tokens"],
        "output": totals["output_tokens"],
        "context": context,
        "billable": round(billable),
        "tools": dict(tools.most_common()),
    }


def print_one(s):
    print(f"\n{os.path.basename(s['path'])}  ({s['model']}, {s['turns']} assistant turns)")
    print(f"  input            {s['input']:>10,}")
    print(f"  cache creation   {s['cache_creation']:>10,}")
    print(f"  cache read       {s['cache_read']:>10,}")
    print(f"  output           {s['output']:>10,}")
    print(f"  context total    {s['context']:>10,}   <- what the model processed")
    print(f"  billable-equiv   {s['billable']:>10,}   <- cache reads at 1/{CACHE_READ_DISCOUNT}")
    if s["tools"]:
        print("  tool calls:")
        for name, n in s["tools"].items():
            print(f"    {n:>3}x {name}")


def print_compare(sessions):
    print()
    header = ["", *[os.path.basename(s["path"])[:22] for s in sessions]]
    rows = [
        ("assistant turns", [f"{s['turns']:,}" for s in sessions]),
        ("context total", [f"{s['context']:,}" for s in sessions]),
        ("billable-equiv", [f"{s['billable']:,}" for s in sessions]),
        ("output", [f"{s['output']:,}" for s in sessions]),
        ("tool calls", [f"{sum(s['tools'].values()):,}" for s in sessions]),
    ]
    width = max(len(h) for h in header) + 2
    print(" | ".join(h.ljust(width) for h in header))
    print("-" * (width + 3) * len(header))
    for label, cells in rows:
        print(" | ".join([label.ljust(width), *[c.ljust(width) for c in cells]]))

    if len(sessions) == 2:
        a, b = sessions
        for field in ("context", "billable"):
            if b[field]:
                print(f"\n{field}: {a[field]:,} vs {b[field]:,} "
                      f"-> {a[field] / b[field]:.2f}x")
        print("\nRatios are only meaningful if both sessions ran the same brief "
              "on the same model with the same starting state. Nothing here can "
              "check that for you -- see SUBSCRIPTION.md.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", help="paths to session .jsonl transcripts")
    ap.add_argument("--list", action="store_true", help="show the newest transcripts and exit")
    ap.add_argument("--compare", action="store_true", help="print a side-by-side table")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if args.list:
        found = find_sessions()
        if not found:
            sys.exit(f"No transcripts under {transcript_dir()}")
        print(f"Newest transcripts under {transcript_dir()}:\n")
        for mtime, path in found:
            import time
            print(f"  {time.strftime('%Y-%m-%d %H:%M', time.localtime(mtime))}  {path}")
        return

    if not args.sessions:
        ap.error("give one or more session .jsonl paths, or --list")

    missing = [p for p in args.sessions if not os.path.isfile(p)]
    if missing:
        sys.exit("not found: " + ", ".join(missing))

    parsed = [read_session(p) for p in args.sessions]
    if args.json:
        print(json.dumps(parsed, ensure_ascii=False, indent=2))
        return
    for s in parsed:
        print_one(s)
    if args.compare and len(parsed) > 1:
        print_compare(parsed)


if __name__ == "__main__":
    main()
