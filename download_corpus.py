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
import random
import re
import sys
import time
import urllib.error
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


def _ssl_context():
    """Build an SSL context with a working CA store.

    The python.org macOS build ships without a usable system CA store, so
    stdlib urllib fails with CERTIFICATE_VERIFY_FAILED. Prefer the OS trust
    store (truststore, already a dependency of the anthropic SDK), fall back to
    certifi's bundle, then to the default context.
    """
    import ssl
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        pass
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


_SSL_CTX = None
MIN_INTERVAL = 1.0          # seconds between requests (be polite to the API)
MAX_RETRIES = 6             # on HTTP 429 / 503
_last_request_at = [0.0]    # mutable cell for the last-request timestamp


def _get(url: str, params: dict) -> dict:
    """GET a JSON API response, with polite pacing + backoff on rate limits.

    Wikimedia returns HTTP 429 (Too Many Requests) if called too fast. We space
    requests out and, on 429/503, honor the Retry-After header (or back off
    exponentially) and retry, so a large corpus downloads without being dropped.
    """
    global _SSL_CTX
    if _SSL_CTX is None:
        _SSL_CTX = _ssl_context()
    full = url + "?" + urllib.parse.urlencode(params)

    for attempt in range(MAX_RETRIES):
        # Pace: ensure at least MIN_INTERVAL since the previous request.
        gap = MIN_INTERVAL - (time.time() - _last_request_at[0])
        if gap > 0:
            time.sleep(gap)
        req = urllib.request.Request(full, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=60, context=_SSL_CTX) as resp:
                _last_request_at[0] = time.time()
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            _last_request_at[0] = time.time()
            if err.code in (429, 503) and attempt < MAX_RETRIES - 1:
                retry_after = err.headers.get("Retry-After") if err.headers else None
                if retry_after and str(retry_after).isdigit():
                    delay = float(retry_after)
                else:
                    delay = 2.0 * (2 ** attempt)        # exponential backoff
                time.sleep(min(delay, 60.0) + random.uniform(0, 0.5))
                continue
            raise
    raise RuntimeError("exhausted retries")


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
    saved = skipped = failed = 0
    for i, title in enumerate(titles, 1):
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", title)[:80]
        out_path = DATA_RAW / f"wmf_{safe}.json"
        # Resumable: if we already have this report, don't refetch it. This lets
        # you re-run the download to top up after rate-limit drops.
        if out_path.exists() and out_path.stat().st_size > 0:
            skipped += 1
            continue
        try:
            body = _wikimedia_plaintext(title)
        except Exception as err:  # noqa: BLE001 - keep going on individual failures
            print(f"  ! {title}: {err}", file=sys.stderr)
            failed += 1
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
        out_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        saved += 1
        if i % 25 == 0:
            print(f"  ...{i}/{len(titles)} (new: {saved}, already had: {skipped}, failed: {failed})")
    print(f"New this run: {saved}; already present: {skipped}; failed: {failed}.")
    return saved + skipped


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

    print(f"\nCorpus now has {n} documents in {DATA_RAW}/")
    if n < 100:
        print("  (note: fewer than 100 docs; the study targets 100-300.")
        print("   Re-run this script to top up -- it skips what you already have.)")
    print("Next: python run_experiment.py --sample 10   (smoke test)")
    return 0 if n > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
