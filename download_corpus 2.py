#!/usr/bin/env python3
# =============================================================================
#  download_corpus.py
# -----------------------------------------------------------------------------
#  Fetches a corpus of REAL, openly-licensed incident post-mortems into
#  ./data_raw/ so that run_experiment.py can score them.
#
#  Two sources are supported. READ DATA_SOURCES.md before choosing.
#
#   --source wikimedia   (DEFAULT, RECOMMENDED)
#       Genuinely HUMAN-written incident reports from Wikimedia's wikitech wiki
#       (https://wikitech.wikimedia.org), authored by Wikimedia SREs and
#       licensed CC BY-SA 4.0. These are first-party human documents, which is
#       what the study's "human-written" arm requires. Needs internet access to
#       wikitech.wikimedia.org (run this on your Mac, not in a restricted CI).
#
#   --source icco
#       The icco/postmortems corpus (GPLv3). CONVENIENT but NOT a clean human
#       baseline: per that repo's README, each entry's BODY is a Gemini-EXPANDED
#       description and only the one-line `summary` is the original human text.
#       Using these bodies as the "human" condition confounds the human-vs-AI
#       comparison. Provided for pilot/plumbing runs and transparency only.
#
#  Stdlib-only (urllib/json/re) so it runs on a clean Python 3.9+ with no pip.
#
#  Examples:
#     python download_corpus.py                      # wikimedia, up to 300 docs
#     python download_corpus.py --limit 150
#     python download_corpus.py --source icco        # flagged corpus
# =============================================================================

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATA_RAW = Path(__file__).resolve().parent / "data_raw"
USER_AGENT = (
    "ProComm-accountability-research/1.0 "
    "(academic study; contact: replace-with-your-email)"
)

WIKITECH_API = "https://wikitech.wikimedia.org/w/api.php"
WIKITECH_CATEGORY = "Category:Incident documentation"


def _get(url: str, params: dict) -> dict:
    """GET a JSON API response with a descriptive User-Agent (stdlib only)."""
    full = url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(full, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


# -----------------------------------------------------------------------------
# WIKIMEDIA (human, CC BY-SA 4.0)
# -----------------------------------------------------------------------------
def _wikimedia_page_titles(limit: int) -> list:
    """List incident-report page titles from the wikitech category (paginated)."""
    titles, cont = [], {}
    while len(titles) < limit:
        params = {
            "action": "query", "list": "categorymembers",
            "cmtitle": WIKITECH_CATEGORY, "cmtype": "page",
            "cmlimit": "500", "format": "json", **cont,
        }
        data = _get(WIKITECH_API, params)
        members = data.get("query", {}).get("categorymembers", [])
        titles.extend(m["title"] for m in members)
        if "continue" in data:
            cont = data["continue"]
        else:
            break
    return titles[:limit]


def _wikimedia_plaintext(title: str) -> str:
    """Fetch a page as plain text (wikitext stripped)."""
    params = {
        "action": "query", "prop": "extracts", "explaintext": "1",
        "titles": title, "format": "json", "redirects": "1",
    }
    data = _get(WIKITECH_API, params)
    pages = data.get("query", {}).get("pages", {})
    for _, page in pages.items():
        return page.get("extract", "") or ""
    return ""


def _extract_summary_section(plaintext: str) -> str:
    """Pull the text under a 'Summary' heading as the neutral incident summary.

    Wikimedia incident reports use a standard template whose first section is
    'Summary'. If not found, return '' and let the loader fall back to the first
    few sentences of the body.
    """
    # explaintext renders headings as lines like "Summary" / "== Summary =="
    m = re.search(r"(?im)^[=\s]*summary[=\s]*$\s*(.+?)(?=^\s*[A-Z][^\n]{0,60}$|\Z)",
                  plaintext, flags=re.DOTALL | re.MULTILINE)
    if m:
        return " ".join(m.group(1).split())[:1200]
    return ""


def fetch_wikimedia(limit: int) -> int:
    print(f"Source: Wikimedia wikitech incident reports (CC BY-SA 4.0, human-written).")
    titles = _wikimedia_page_titles(limit)
    print(f"Found {len(titles)} incident-report pages; downloading up to {limit}...")
    n = 0
    for i, title in enumerate(titles, 1):
        try:
            body = _wikimedia_plaintext(title)
        except Exception as err:  # noqa: BLE001 - keep going on individual failures
            print(f"  ! {title}: {err}", file=sys.stderr)
            continue
        if len(body.strip()) < 400:   # skip stubs / redirects
            continue
        url = "https://wikitech.wikimedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
        record = {
            "url": url,
            "title": title,
            "summary": _extract_summary_section(body),  # may be '' -> loader fallback
            "description": body,
            "license": "CC BY-SA 4.0",
            "source": "wikitech.wikimedia.org",
        }
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", title)[:80]
        (DATA_RAW / f"wmf_{safe}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        n += 1
        if i % 25 == 0:
            print(f"  ...{i}/{len(titles)} ({n} saved)")
        time.sleep(0.2)  # be polite to the API
    return n


# -----------------------------------------------------------------------------
# ICCO (flagged: AI-expanded bodies, GPLv3)
# -----------------------------------------------------------------------------
def fetch_icco(limit: int) -> int:
    print("Source: icco/postmortems (GPLv3).")
    print("  WARNING: bodies are Gemini-EXPANDED, not original human text. Only the")
    print("  one-line `summary` is human. See DATA_SOURCES.md. Not a clean human baseline.")
    import subprocess
    import tempfile
    tmp = tempfile.mkdtemp(prefix="icco_")
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/icco/postmortems", tmp],
        check=True, capture_output=True)
    data_dir = Path(tmp) / "data"
    files = sorted(data_dir.glob("*.md"))[:limit]
    n = 0
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        # Split YAML frontmatter from body.
        m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, flags=re.DOTALL)
        if not m:
            continue
        front, body = m.group(1), m.group(2).strip()
        def field(name: str) -> str:
            mm = re.search(rf"(?m)^{name}:\s*(.+)$", front)
            return mm.group(1).strip() if mm else ""
        record = {
            "url": field("url"),
            "title": field("title"),
            "summary": field("summary"),
            "description": body,
            "license": "GPL-3.0 (bodies Gemini-expanded)",
            "source": "github.com/icco/postmortems",
        }
        if len(body) < 300:
            continue
        (DATA_RAW / f"icco_{f.stem}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description="Download a real post-mortem corpus into ./data_raw/.")
    ap.add_argument("--source", choices=["wikimedia", "icco"], default="wikimedia")
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    if args.source == "wikimedia":
        n = fetch_wikimedia(args.limit)
    else:
        n = fetch_icco(args.limit)

    print(f"\nSaved {n} documents to {DATA_RAW}/")
    if n < 100:
        print("  (note: fewer than 100 docs; the study targets 100-300.)")
    print("Next: python run_experiment.py --sample 10   (smoke test)")
    return 0 if n > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
