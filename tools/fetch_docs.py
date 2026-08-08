#!/usr/bin/env python3
"""Fetch and snapshot the Agent API docs page (public, no auth) for offline processing.

The page is server-rendered plain HTML (no JS required to see the content),
so a plain GET is enough -- no browser automation needed.
"""
import os
import time
import urllib.request

URL = "https://lk.vibemarketolog.ru/docs/agent-api"
RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw")


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "vibemarketolog-agent-preflight/docs-fetch"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        content = resp.read().decode("utf-8")
    stamp = time.strftime("%Y-%m-%d")
    path = os.path.join(RAW_DIR, f"agent-api.{stamp}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Saved {len(content)} bytes to {path}")
    return path


if __name__ == "__main__":
    main()
