# Data sources, provenance, and licensing

This study requires a corpus of **real, human-written** incident post-mortems.
The data is fetched at runtime into `data_raw/` by `download_corpus.py` and is
**not** redistributed in this repository, so each user obtains it under its
upstream license.

## Primary (default): Wikimedia wikitech incident reports

- **What:** First-party incident reports written by Wikimedia Foundation
  site-reliability engineers, published on `wikitech.wikimedia.org`.
- **Why it's the right baseline:** They are genuinely **human-authored**
  operational documents following a consistent template (Summary, Timeline,
  Impact, Detection, Conclusions, Actionables) — exactly the genre this study
  measures, and not machine-generated.
- **License:** CC BY-SA 4.0. If you redistribute any report text or a derivative
  of it, you must attribute Wikimedia and share alike. This repo distributes only
  aggregate statistics and code, not the report text.
- **Fetch:** `python download_corpus.py --source wikimedia` (default).

## Available but flagged: `icco/postmortems`

- **What:** A structured corpus at <https://github.com/icco/postmortems>
  (published at <https://postmortems.app>), built on `danluu/post-mortems`.
- **Caveat (important):** Per that repo's own README, each entry's **body is a
  Gemini-expanded description**, and "the original one-liner moves to `summary:`
  whenever the body is rewritten." So the bodies are **machine-generated**; only
  the one-line `summary` is original human text. Using these bodies as the
  "human-written" condition would compare AI-expanded text against AI-generated
  text and **confound** the study.
- **License:** GPL-3.0. The underlying incidents also derive from third-party
  corporate post-mortems that carry their own copyrights.
- **Use:** Pilots, plumbing tests, and transparency only —
  `python download_corpus.py --source icco`.

## Other known open collections (links, not full text)

- `danluu/post-mortems` — a curated list of links to post-mortems on external
  (often copyrighted) sites. Useful as an index, not as openly-licensed full text.
- `lorin/major-incidents` — similar curated index.

## Ethics / fair use note

Scoring publicly available documents to produce aggregate measurements is a
standard research use. This repository keeps the corpus out of version control,
reports only aggregate statistics, and quotes at most short evidence snippets in
per-document score files. If you publish, confirm your venue's expectations for
data redistribution and attribution, especially the CC BY-SA 4.0 share-alike
term for any Wikimedia text you reproduce.
