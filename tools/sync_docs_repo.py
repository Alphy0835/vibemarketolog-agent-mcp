#!/usr/bin/env python3
"""
Publishes the generated doc corpus into the vibemarketolog-docs repo, and
checks that the two have not drifted apart.

Why two repos at all. They are aimed at different consumers and have different
blast radii:

  vibemarketolog-agent-mcp (this one)  the agent's toolbelt. Reads a token,
                                      uploads files, spends balance. You give
                                      this to a trusted process.
  vibemarketolog-docs                  the knowledge base -- a wiki you could
                                      host, hand to any model, or drop into a
                                      Confluence-shaped hole. It has no token,
                                      no network calls and nothing that can
                                      cost money, so it is safe to publish and
                                      safe to give to anything.

What that split must NOT mean is two copies of the same files maintained by
hand. The build toolchain lives here and only here; the docs repo is a
published artifact of it, the way a dist/ directory is. This script is the
publish step, and `--check` is the guard that fails CI when someone edits the
copy instead of the source.

    python tools/sync_docs_repo.py --target ../vibemarketolog-docs
    python tools/sync_docs_repo.py --target ../vibemarketolog-docs --check
"""
import argparse
import filecmp
import glob
import hashlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Generated corpus + the shared search core. Everything else in the docs repo
# (README, PORTING.md, its own tests, docs_server.py) is that repo's own
# content and is never touched from here.
SYNCED = [
    "docs/*.md", "docs/index.json", "docs/endpoints.json",
    "docs/synonyms.json", "docs/MANIFEST.json",
    "llms.txt", "llms-full.txt",
    "site/*.html",
    "tools/docsearch.py", "tools/build_docs.py", "tools/fetch_docs.py",
    "raw/*.html",
    "LICENSE",
]


def _expand(patterns):
    out = []
    for pattern in patterns:
        matches = sorted(glob.glob(os.path.join(ROOT, pattern)))
        if not matches:
            print(f"  warning: nothing matched {pattern}", file=sys.stderr)
        out.extend(os.path.relpath(m, ROOT).replace("\\", "/") for m in matches)
    return out


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default=os.path.join(ROOT, "..", "vibemarketolog-docs"),
                    help="path to a vibemarketolog-docs checkout")
    ap.add_argument("--check", action="store_true",
                    help="report drift and exit non-zero instead of copying (for CI)")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    target = os.path.abspath(args.target)
    if not os.path.isdir(target):
        sys.exit(f"Target is not a directory: {target}\n"
                 f"Clone vibemarketolog-docs next to this repo, or pass --target.")

    files = _expand(SYNCED)
    missing, differing, copied = [], [], []

    for rel in files:
        src, dst = os.path.join(ROOT, rel), os.path.join(target, rel)
        if not os.path.exists(dst):
            missing.append(rel)
        elif not filecmp.cmp(src, dst, shallow=False):
            differing.append(rel)
        if not args.check:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(rel)

    if args.check:
        if missing or differing:
            print("Docs repo is out of sync with the generator.\n")
            for rel in missing:
                print(f"  missing:   {rel}")
            for rel in differing:
                print(f"  differs:   {rel}  ({_sha(os.path.join(ROOT, rel))[:12]} here, "
                      f"{_sha(os.path.join(target, rel))[:12]} there)")
            print("\nThe corpus is generated here and published there. Fix by re-running "
                  "the build and then:\n  python tools/sync_docs_repo.py --target "
                  f"{args.target}\nDo not hand-edit the copy.")
            return 1
        print(f"In sync: {len(files)} files match {target}")
        return 0

    manifest_path = os.path.join(ROOT, "docs", "MANIFEST.json")
    corpus = "?"
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            corpus = json.load(f).get("corpus_sha256", "?")[:12]
    print(f"Copied {len(copied)} files to {target} (corpus {corpus})")
    if missing or differing:
        print(f"  {len(missing)} new, {len(differing)} updated -- commit them in the docs repo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
