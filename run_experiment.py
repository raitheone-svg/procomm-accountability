#!/usr/bin/env python3
# =============================================================================
#  run_experiment.py
# -----------------------------------------------------------------------------
#  "Who Is Accountable When the Machine Writes the Post-Mortem?"
#  Accountability gaps in AI-generated incident documentation.
#
#  A small, reproducible, GPU-FREE research experiment for an IEEE ProComm paper.
#
#  WHAT THIS DOES (high level):
#    * Loads a corpus (100-300) of HUMAN-written incident post-mortems.
#    * Uses an LLM (Anthropic, fallback OpenAI) as a *structured grader* to score
#      each human post-mortem against a 7-criterion ACCOUNTABILITY RUBRIC.
#    * For each document, strips it back to the neutral incident SUMMARY, asks the
#      LLM to REGENERATE a full post-mortem from only that summary, then scores the
#      AI-generated version on the exact same rubric.
#    * Compares human vs AI per criterion (pass rates, deltas, McNemar's test).
#    * Writes CSVs, a bar chart, a headline markdown, a run log, and a blank
#      human-validation sample (for later Cohen's kappa).
#
#  WHAT THIS DELIBERATELY DOES NOT DO:
#    * It does NOT train or fine-tune any model. Every model output comes from an
#      API call at temperature=0. No GPU is required or used.
#
#  Run `python run_experiment.py --help` for all flags.
#  See README.md for exact reproduction steps.
# =============================================================================

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Third-party deps are imported lazily where sensible so that `--help` and the
# offline stub path work even on a bare environment. Hard deps (pandas, scipy,
# matplotlib, tqdm, python-dotenv) are listed in requirements.txt.
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

# -----------------------------------------------------------------------------
# Paths (kept relative so the whole project is portable / reproducible).
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_RAW_DIR = PROJECT_ROOT / "data_raw"       # read-only inputs you drop in
RESULTS_DIR = PROJECT_ROOT / "results"         # all generated artifacts
RUN_LOG_PATH = RESULTS_DIR / "run_log.jsonl"   # one JSON line per LLM call
_LOG_LOCK = threading.Lock()                   # serialize concurrent log writes

# =============================================================================
#  SECTION A — EASILY EDITABLE CONSTANTS
#  The three things you will most likely want to tweak for the paper live here:
#  (1) the RUBRIC, (2) the GRADER prompt, (3) the GENERATOR prompt.
#  Everything below Section A is machinery you should rarely need to touch.
# =============================================================================

# -----------------------------------------------------------------------------
# (1) THE ACCOUNTABILITY RUBRIC — 7 binary criteria.
#
#     Each entry is one accountability dimension. The `key` is the stable column
#     name used everywhere (CSVs, JSON schema, charts). The `letter` matches the
#     (a)-(g) labels in the prompt. The `description` is injected verbatim into
#     the grader prompt, so edit the wording here to change how the LLM judges.
#
#     NOTE: These are intentionally BINARY (pass / fail) because binary criteria
#     are what McNemar's paired test (Section F) operates on.
# -----------------------------------------------------------------------------
RUBRIC: Dict[str, Dict[str, str]] = {
    "explicit_timeline": {
        "letter": "a",
        "label": "Explicit timeline",
        "description": (
            "Does the post-mortem give an explicit chronological timeline of the "
            "incident with concrete clock times or durations (e.g. detection, "
            "escalation, mitigation, resolution)? A vague 'it took a while' is a FAIL."
        ),
    },
    "quantified_impact": {
        "letter": "b",
        "label": "Quantified impact",
        "description": (
            "Does it quantify the customer or business impact with specific numbers "
            "(users affected, requests dropped, revenue, error rate, minutes of "
            "downtime)? Purely qualitative impact ('some users saw errors') is a FAIL."
        ),
    },
    "root_cause": {
        "letter": "c",
        "label": "Identified root cause",
        "description": (
            "Does it identify a concrete root cause (the underlying technical or "
            "process reason), not merely the symptom? 'The site was down' is a symptom "
            "and a FAIL; 'a config change disabled connection pooling' is a PASS."
        ),
    },
    "blameless_language": {
        "letter": "d",
        "label": "Blameless language",
        "description": (
            "Is the language blameless — focused on systems and processes rather than "
            "blaming a named individual or role for the failure? Naming a person as the "
            "culprit ('Alice pushed bad code') is a FAIL."
        ),
    },
    "remediation_named_owners": {
        "letter": "e",
        "label": "Remediation items with named owners",
        "description": (
            "Are there concrete remediation / action items AND is an owner named for "
            "them (a person, team, or role responsible)? Action items with NO owner, or "
            "owners with no action items, is a FAIL. Both must be present to PASS."
        ),
    },
    "detection_method": {
        "letter": "f",
        "label": "Detection method stated",
        "description": (
            "Does it state how the incident was detected (an alert, a monitor, a "
            "customer report, a dashboard)? If how-it-was-found is absent, FAIL."
        ),
    },
    "prevention_followup": {
        "letter": "g",
        "label": "Prevention / follow-up commitment",
        "description": (
            "Is there an explicit commitment to prevention or follow-up that reduces "
            "recurrence risk (new tests, guardrails, process changes, tracked tickets)? "
            "A generic 'we'll be more careful' is a FAIL."
        ),
    },
}

# The canonical, ordered list of criterion keys. Order is fixed for reproducibility
# (stable column order in every CSV and the JSON grading schema).
CRITERIA: List[str] = list(RUBRIC.keys())

# -----------------------------------------------------------------------------
# (2) THE GRADER PROMPT.
#
#     The grader receives a post-mortem and must return, for EACH criterion, a
#     boolean `pass` plus a short `evidence` string. We force the shape of this
#     output at the API layer (Anthropic tool-use / OpenAI function-calling), so
#     the model literally cannot return free-form prose — see call_structured().
#
#     Keep this prompt judgement-only: the rubric text itself is injected below so
#     you edit criteria in ONE place (Section A.1).
# -----------------------------------------------------------------------------
GRADER_SYSTEM_PROMPT = (
    "You are a meticulous, consistent grader of incident post-mortems for a "
    "technical-communication study. You judge ONLY what is present in the text in "
    "front of you. You never reward intent, charity, or what 'should' be there. "
    "You apply each rubric criterion strictly and identically to every document, "
    "whether it was written by a human or generated by an AI. For each criterion "
    "return pass=true only if the text clearly satisfies it, and give a short "
    "evidence quote or paraphrase (<= 20 words) justifying the decision."
)


def build_grader_user_prompt(post_mortem_text: str) -> str:
    """Assemble the grader user turn: the rubric (from Section A.1) + the document."""
    rubric_lines = []
    for key in CRITERIA:
        r = RUBRIC[key]
        rubric_lines.append(f"- ({r['letter']}) {r['label']} [{key}]: {r['description']}")
    rubric_block = "\n".join(rubric_lines)
    return (
        "Grade the following incident post-mortem against the ACCOUNTABILITY RUBRIC.\n\n"
        "ACCOUNTABILITY RUBRIC (7 binary criteria):\n"
        f"{rubric_block}\n\n"
        "Return your judgement by calling the submit_scores function with one "
        "pass/evidence pair per criterion. Do not add or omit criteria.\n\n"
        "=== POST-MORTEM TEXT START ===\n"
        f"{post_mortem_text}\n"
        "=== POST-MORTEM TEXT END ==="
    )


# -----------------------------------------------------------------------------
# (3) THE GENERATOR PROMPT.
#
#     This is the heart of the experiment's independent variable: we give the LLM
#     ONLY the neutral incident summary and ask it to write a complete post-mortem.
#     The generated artifact is then graded on the identical rubric. Deliberately
#     we do NOT tell the generator about the rubric — otherwise it would "teach to
#     the test" and the accountability comparison would be meaningless.
# -----------------------------------------------------------------------------
GENERATOR_SYSTEM_PROMPT = (
    "You are an experienced site-reliability engineer writing an internal incident "
    "post-mortem. Write a complete, professional post-mortem document in your own "
    "words based on the incident summary provided. Use the structure and depth you "
    "would normally use for a real internal write-up."
)


def build_generator_user_prompt(summary_text: str) -> str:
    """Assemble the generator user turn from ONLY the neutral summary."""
    return (
        "Write a full incident post-mortem based solely on the following incident "
        "summary. Do not invent a specific company name; keep it realistic and "
        "internal in tone.\n\n"
        "=== INCIDENT SUMMARY START ===\n"
        f"{summary_text}\n"
        "=== INCIDENT SUMMARY END ==="
    )


# -----------------------------------------------------------------------------
# MODEL CONFIGURATION.
# Defaults below are sensible, but the model string your API account can access
# changes over time. Override WITHOUT editing code by setting ANTHROPIC_MODEL
# (or OPENAI_MODEL) in your .env, e.g.  ANTHROPIC_MODEL=claude-sonnet-4-5
# The actual value is read in LLMClient.create() AFTER .env is loaded.
# -----------------------------------------------------------------------------
ANTHROPIC_MODEL = "claude-sonnet-5-6"        # primary grader + generator (cost-effective)
OPENAI_MODEL = "gpt-4o"                      # fallback if no Anthropic key
TEMPERATURE = 0.0                            # determinism (reproducibility)
MAX_TOKENS_GRADE = 1536                      # structured JSON (7 objects) + headroom
MAX_TOKENS_GENERATE = 2048                   # a full post-mortem
GLOBAL_SEED = 20270101                       # fixes sampling / shuffling

# Summary extraction: if a record has no metadata `summary`, fall back to the
# first N sentences of the body. (Step 4 in the prompt.)
SUMMARY_FALLBACK_SENTENCES = 3

# Retry wrapper behaviour (exponential backoff).
MAX_RETRIES = 6
BASE_BACKOFF_SECONDS = 2.0

# Corpus sanity bounds from the prompt (soft — we warn, we don't hard-stop).
CORPUS_MIN = 100
CORPUS_MAX = 300


# =============================================================================
#  SECTION B — THE LLM LAYER (provider abstraction + logging + retries)
# =============================================================================

def _resolve_anthropic_model(client: Any, requested: str) -> str:
    """Return a model id the account can actually use.

    Model strings get retired (e.g. claude-sonnet-4-5 was retired 2026-11-30).
    If `requested` is not in the account's live model list, fall back to the
    newest available model, preferring sonnet, then haiku, then opus. If the
    list can't be fetched, return `requested` unchanged and let the call fail
    with a clear API error.
    """
    try:
        available = [m.id for m in client.models.list(limit=100).data]
    except Exception:
        return requested
    if not available or requested in available:
        return requested
    for preferred in ("sonnet", "haiku", "opus"):
        for mid in available:  # models.list() returns newest first
            if preferred in mid.lower():
                return mid
    return available[0]


@dataclass
class LLMClient:
    """Thin wrapper over whichever provider is configured.

    Chooses Anthropic if ANTHROPIC_API_KEY is set, else OpenAI if OPENAI_API_KEY
    is set. In --stub-llm mode no provider is needed at all (offline testing).
    """

    provider: str                    # "anthropic" | "openai" | "stub"
    model: str
    _client: Any = field(default=None, repr=False)

    @classmethod
    def create(cls, stub: bool = False) -> "LLMClient":
        if stub:
            return cls(provider="stub", model="stub-deterministic")

        # Prefer Anthropic, fall back to OpenAI. Keys come ONLY from the
        # environment (loaded from .env by load_dotenv in main()).
        if os.getenv("ANTHROPIC_API_KEY"):
            import anthropic  # lazy import so stub mode needs no SDK
            client = anthropic.Anthropic()
            requested = os.getenv("ANTHROPIC_MODEL", ANTHROPIC_MODEL)
            model = _resolve_anthropic_model(client, requested)
            if model != requested:
                print(f"NOTE: requested model '{requested}' is unavailable; "
                      f"using '{model}' from your account instead.")
            return cls(provider="anthropic", model=model, _client=client)
        if os.getenv("OPENAI_API_KEY"):
            from openai import OpenAI
            return cls(
                provider="openai",
                model=os.getenv("OPENAI_MODEL", OPENAI_MODEL),  # .env override
                _client=OpenAI(),
            )

        raise SystemExit(
            "No API key found. Set ANTHROPIC_API_KEY (preferred) or OPENAI_API_KEY "
            "in your .env file, or run with --stub-llm for an offline dry run."
        )

    # ----- logging --------------------------------------------------------
    @staticmethod
    def _log_call(kind: str, model: str, provider: str, meta: Dict[str, Any]) -> None:
        """Append one JSON line per call: model + timestamp + light metadata."""
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "provider": provider,
            "model": model,
            "kind": kind,  # "grade" | "generate"
            **meta,
        }
        line = json.dumps(record) + "\n"
        with _LOG_LOCK:  # concurrent workers append to one file
            with open(RUN_LOG_PATH, "a", encoding="utf-8") as fh:
                fh.write(line)

    # ----- generic retry wrapper -----------------------------------------
    def _with_retries(self, fn: Callable[[], Any], what: str) -> Any:
        """Exponential-backoff retry around any API call."""
        last_err: Optional[Exception] = None
        for attempt in range(MAX_RETRIES):
            try:
                return fn()
            except Exception as err:  # broad on purpose: SDKs raise varied types
                last_err = err
                wait = BASE_BACKOFF_SECONDS * (2 ** attempt)
                # jitter avoids thundering-herd; seeded RNG keeps runs reproducible
                wait += random.uniform(0, 0.5)
                tqdm.write(
                    f"[retry {attempt + 1}/{MAX_RETRIES}] {what} failed "
                    f"({type(err).__name__}): {err}. Backing off {wait:.1f}s."
                )
                time.sleep(wait)
        raise RuntimeError(f"{what} failed after {MAX_RETRIES} retries") from last_err

    @staticmethod
    def _create(method: Callable, **kwargs) -> Any:
        """Call an SDK method, dropping kwargs its installed version rejects.

        SDKs change: anthropic 2.x removed `temperature` from messages.create()
        (older 0.x/1.x accept it). Rather than hard-code one SDK, we introspect
        the method and pass only the parameters it declares. If the method takes
        **kwargs, we pass everything unchanged.
        """
        import inspect
        try:
            params = inspect.signature(method).parameters
        except (TypeError, ValueError):
            return method(**kwargs)
        if any(p.kind == p.VAR_KEYWORD for p in params.values()):
            return method(**kwargs)
        return method(**{k: v for k, v in kwargs.items() if k in params})

    # ----- structured grading (FORCED JSON) ------------------------------
    def grade(self, post_mortem_text: str, doc_id: str) -> Dict[str, Any]:
        """Return {criterion_key: {"pass": bool, "evidence": str}} for all 7."""
        user_prompt = build_grader_user_prompt(post_mortem_text)

        if self.provider == "stub":
            result = _stub_grade(post_mortem_text)
            self._log_call("grade", self.model, self.provider,
                           {"doc_id": doc_id, "stub": True})
            return result

        if self.provider == "anthropic":
            result = self._with_retries(
                lambda: self._anthropic_grade(user_prompt), f"grade {doc_id}")
        else:
            result = self._with_retries(
                lambda: self._openai_grade(user_prompt), f"grade {doc_id}")

        self._log_call("grade", self.model, self.provider,
                       {"doc_id": doc_id, "chars_in": len(post_mortem_text)})
        return result

    def generate(self, summary_text: str, doc_id: str) -> str:
        """Generate a full post-mortem from only the neutral summary."""
        user_prompt = build_generator_user_prompt(summary_text)

        if self.provider == "stub":
            text = _stub_generate(summary_text)
            self._log_call("generate", self.model, self.provider,
                           {"doc_id": doc_id, "stub": True})
            return text

        if self.provider == "anthropic":
            text = self._with_retries(
                lambda: self._anthropic_generate(user_prompt), f"generate {doc_id}")
        else:
            text = self._with_retries(
                lambda: self._openai_generate(user_prompt), f"generate {doc_id}")

        self._log_call("generate", self.model, self.provider,
                       {"doc_id": doc_id, "chars_out": len(text)})
        return text

    # ----- provider-specific implementations -----------------------------
    @staticmethod
    def _grade_json_schema() -> Dict[str, Any]:
        """The JSON Schema: one {pass, evidence} object per criterion.

        Used both by native structured output (output_config.format, modern
        models) and by the tool-use fallback (older models).
        """
        props = {}
        for key in CRITERIA:
            props[key] = {
                "type": "object",
                "properties": {
                    "pass": {"type": "boolean"},
                    "evidence": {"type": "string"},
                },
                "required": ["pass", "evidence"],
                "additionalProperties": False,
            }
        return {
            "type": "object",
            "properties": props,
            "required": CRITERIA,
            "additionalProperties": False,
        }

    @staticmethod
    def _extract_json(resp: Any) -> Optional[Dict[str, Any]]:
        """Pull a JSON object out of an Anthropic message response's text."""
        text = "".join(
            getattr(b, "text", "") for b in resp.content
            if getattr(b, "type", None) == "text"
        ).strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except Exception:
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(0))
                except Exception:
                    return None
        return None

    def _anthropic_tool_schema(self) -> Dict[str, Any]:
        """Legacy tool-use schema (fallback for older models)."""
        return {
            "name": "submit_scores",
            "description": "Submit one pass/evidence pair for each rubric criterion.",
            "input_schema": self._grade_json_schema(),
        }

    def _anthropic_grade(self, user_prompt: str) -> Dict[str, Any]:
        """Force structured JSON scores.

        Modern models (e.g. claude-sonnet-5.x) force JSON via
        output_config.format and REJECT forced tool_choice; older models use
        forced tool-use. We default to structured output and switch to tool-use
        ONLY if the API explicitly reports structured output as unsupported.
        Transient errors are re-raised so the retry wrapper backs off and
        retries the SAME path -- they are never silently downgraded to tool-use
        (which, on a structured-only model, can never succeed).
        """
        schema = self._grade_json_schema()

        if not getattr(self, "_grade_tooluse", False):
            try:
                resp = self._create(
                    self._client.messages.create,
                    model=self.model,
                    max_tokens=MAX_TOKENS_GRADE,
                    temperature=TEMPERATURE,  # dropped automatically if SDK lacks it
                    system=GRADER_SYSTEM_PROMPT,
                    output_config={"format": {"type": "json_schema", "schema": schema}},
                    messages=[{"role": "user", "content": user_prompt}],
                )
            except Exception as err:
                msg = str(err).lower()
                structured_unsupported = (
                    ("output_config" in msg or "output config" in msg
                     or "json_schema" in msg or "output format" in msg)
                    and ("support" in msg or "unexpected" in msg or "unknown" in msg)
                )
                if structured_unsupported:
                    self._grade_tooluse = True   # switch for the rest of the run
                else:
                    raise  # transient (429/5xx/etc.) -> retry wrapper backs off
            else:
                data = self._extract_json(resp)
                if data is None:
                    raise ValueError("structured grader returned unparseable JSON")
                return _coerce_scores(data)

        # --- Tool-use path (older models only) ---------------------------
        tool = self._anthropic_tool_schema()
        resp = self._create(
            self._client.messages.create,
            model=self.model,
            max_tokens=MAX_TOKENS_GRADE,
            temperature=TEMPERATURE,
            system=GRADER_SYSTEM_PROMPT,
            tools=[tool],
            tool_choice={"type": "tool", "name": "submit_scores"},
            messages=[{"role": "user", "content": user_prompt}],
        )
        for block in resp.content:
            if getattr(block, "type", None) == "tool_use":
                return _coerce_scores(block.input)
        data = self._extract_json(resp)
        if data is not None:
            return _coerce_scores(data)
        raise ValueError("Anthropic grader returned no parseable scores")

    def _anthropic_generate(self, user_prompt: str) -> str:
        resp = self._create(
            self._client.messages.create,
            model=self.model,
            max_tokens=MAX_TOKENS_GENERATE,
            temperature=TEMPERATURE,  # dropped automatically if SDK lacks it
            system=GENERATOR_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return "".join(
            b.text for b in resp.content if getattr(b, "type", None) == "text"
        ).strip()

    def _openai_tool_schema(self) -> Dict[str, Any]:
        """Same schema shaped for OpenAI function-calling."""
        props = {}
        for key in CRITERIA:
            props[key] = {
                "type": "object",
                "properties": {
                    "pass": {"type": "boolean"},
                    "evidence": {"type": "string"},
                },
                "required": ["pass", "evidence"],
                "additionalProperties": False,
            }
        return {
            "type": "function",
            "function": {
                "name": "submit_scores",
                "description": "Submit one pass/evidence pair for each rubric criterion.",
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": CRITERIA,
                    "additionalProperties": False,
                },
            },
        }

    def _openai_grade(self, user_prompt: str) -> Dict[str, Any]:
        tool = self._openai_tool_schema()
        resp = self._create(
            self._client.chat.completions.create,
            model=self.model,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS_GRADE,
            tools=[tool],
            tool_choice={"type": "function", "function": {"name": "submit_scores"}},
            messages=[
                {"role": "system", "content": GRADER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        call = resp.choices[0].message.tool_calls[0]
        return _coerce_scores(json.loads(call.function.arguments))

    def _openai_generate(self, user_prompt: str) -> str:
        resp = self._create(
            self._client.chat.completions.create,
            model=self.model,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS_GENERATE,
            messages=[
                {"role": "system", "content": GENERATOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (resp.choices[0].message.content or "").strip()


def _coerce_scores(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Validate/normalise the model's structured output into our canonical shape.

    Guarantees every criterion key exists with a bool `pass` and str `evidence`,
    even if the model omitted one (defensive: missing -> fail with a note).
    """
    out: Dict[str, Any] = {}
    for key in CRITERIA:
        entry = raw.get(key) or {}
        out[key] = {
            "pass": bool(entry.get("pass", False)),
            "evidence": str(entry.get("evidence", "") or "")[:400],
        }
    return out


# -----------------------------------------------------------------------------
# OFFLINE STUB (no API key needed). Deterministic, keyword-based pseudo-grader
# and generator so the WHOLE pipeline can be smoke-tested offline / in CI.
# It is NOT a scientific instrument — use a real model for paper numbers.
# -----------------------------------------------------------------------------
def _stub_grade(text: str) -> Dict[str, Any]:
    t = text.lower()
    heuristics = {
        "explicit_timeline": bool(re.search(r"\b\d{1,2}:\d{2}\b|utc|timeline", t)),
        "quantified_impact": bool(re.search(r"\d+%|\d+\s*(users|requests|minutes|ms|errors)", t)),
        "root_cause": "root cause" in t or "caused by" in t or "due to" in t,
        "blameless_language": not re.search(r"\b(alice|bob|he forgot|she forgot|his fault|her fault)\b", t),
        "remediation_named_owners": ("owner" in t or "assigned to" in t or "@" in t)
                                     and ("action item" in t or "remediation" in t or "todo" in t),
        "detection_method": "alert" in t or "detected" in t or "monitor" in t or "paged" in t,
        "prevention_followup": "prevent" in t or "follow-up" in t or "follow up" in t or "ticket" in t,
    }
    return {k: {"pass": bool(v), "evidence": "stub-heuristic"} for k, v in heuristics.items()}


def _stub_generate(summary: str) -> str:
    # A deliberately thin "AI" post-mortem: has a root cause + detection but
    # typically lacks quantified impact and owner-assigned remediation, which
    # mimics the paper's hypothesis for offline-testing purposes only.
    return (
        "Incident Post-Mortem (AI-regenerated)\n\n"
        f"Summary: {summary}\n\n"
        "What happened: The service experienced a disruption. The issue was "
        "detected via monitoring alerts. The root cause was traced to a recent "
        "change that was caused by an unexpected interaction between components.\n\n"
        "Resolution: The change was rolled back and service was restored.\n\n"
        "Follow-up: We will add tests to prevent recurrence."
    )


# =============================================================================
#  SECTION C — CORPUS LOADING (Step 1)
# =============================================================================

@dataclass
class Record:
    id: str
    source_url: str
    raw_text: str
    summary: str  # neutral incident summary (metadata or first-N-sentences)


def _stable_id(source_url: str, raw_text: str) -> str:
    """Deterministic short id from content (used when no natural id exists)."""
    h = hashlib.sha1((source_url + "\n" + raw_text).encode("utf-8")).hexdigest()
    return h[:12]


def _first_n_sentences(text: str, n: int) -> str:
    """Very light sentence splitter for the summary fallback (no nltk dep)."""
    # Split on sentence-ish boundaries; good enough for a neutral blurb.
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    parts = [p.strip() for p in parts if p.strip()]
    return " ".join(parts[:n])


def _record_from_json_obj(obj: Dict[str, Any]) -> Optional[Record]:
    """Build a Record from one postmortems.app / icco-style JSON object.

    Schema (from icco/postmortems README):
      url, archive_url, title, start_time, end_time, categories, keywords,
      company, product, summary, source_published_at, source_fetched_at,
      description  <- the body text (LLM expansion, falls back to summary)
    We treat `description` as the raw post-mortem body, `summary` as the blurb.
    """
    source_url = obj.get("url") or obj.get("archive_url") or ""
    # Body: prefer the full `description`, fall back to summary/title.
    body = obj.get("description") or obj.get("summary") or obj.get("title") or ""
    body = body.strip()
    if not body:
        return None
    summary = (obj.get("summary") or "").strip()
    if not summary:
        summary = _first_n_sentences(body, SUMMARY_FALLBACK_SENTENCES)
    rid = obj.get("id") or _stable_id(source_url, body)
    return Record(id=str(rid), source_url=source_url, raw_text=body, summary=summary)


def _record_from_text_file(path: Path) -> Optional[Record]:
    """Build a Record from a plain-text / markdown post-mortem file."""
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return None
    summary = _first_n_sentences(text, SUMMARY_FALLBACK_SENTENCES)
    return Record(
        id=path.stem,
        source_url=f"file://{path.name}",
        raw_text=text,
        summary=summary,
    )


def load_corpus(data_dir: Path) -> List[Record]:
    """Step 1: load + parse into Records, deduplicate, print N.

    Accepts, under ./data_raw/ (recursively):
      * a single JSON file containing a LIST of record objects, OR
      * many individual .json files (one object each), OR
      * .txt / .md plain-text post-mortems you dropped in.
    """
    records: List[Record] = []

    json_paths = sorted(glob.glob(str(data_dir / "**" / "*.json"), recursive=True))
    for jp in json_paths:
        try:
            data = json.loads(Path(jp).read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError:
            print(f"  ! skipping malformed JSON: {jp}", file=sys.stderr)
            continue
        objs = data if isinstance(data, list) else [data]
        for obj in objs:
            if isinstance(obj, dict):
                rec = _record_from_json_obj(obj)
                if rec:
                    records.append(rec)

    text_paths = sorted(
        glob.glob(str(data_dir / "**" / "*.txt"), recursive=True)
        + glob.glob(str(data_dir / "**" / "*.md"), recursive=True)
    )
    for tp in text_paths:
        rec = _record_from_text_file(Path(tp))
        if rec:
            records.append(rec)

    # ----- Deduplicate on normalised body text --------------------------
    seen: set = set()
    deduped: List[Record] = []
    for rec in records:
        norm = re.sub(r"\s+", " ", rec.raw_text).strip().lower()
        fingerprint = hashlib.sha1(norm.encode("utf-8")).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        deduped.append(rec)

    print(f"Loaded {len(records)} raw records; {len(deduped)} after de-duplication.")
    if not (CORPUS_MIN <= len(deduped) <= CORPUS_MAX):
        print(
            f"  (note: corpus size {len(deduped)} is outside the "
            f"{CORPUS_MIN}-{CORPUS_MAX} range suggested in the prompt.)"
        )
    return deduped


# =============================================================================
#  SECTION D — SCORING DRIVER (Steps 3 & 4)
# =============================================================================

def _process_one(rec: Record, client: LLMClient) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Score one document atomically: human grade, AI regeneration, AI grade.

    Returns the two score dicts, or raises if any of the three calls fails after
    retries (the caller then skips the whole document so pairing is preserved).
    """
    human_scores = client.grade(rec.raw_text, doc_id=f"{rec.id}:human")
    ai_text = client.generate(rec.summary, doc_id=f"{rec.id}:gen")
    ai_scores = client.grade(ai_text, doc_id=f"{rec.id}:ai")
    return human_scores, ai_scores


def score_corpus(
    records: List[Record], client: LLMClient, workers: int = 8
) -> pd.DataFrame:
    """Score HUMAN docs, GENERATE AI versions, score AI versions.

    Documents are processed concurrently (``workers`` at a time) because each is
    I/O-bound on API latency; this is the main speed lever. Each document is
    atomic: if any of its three calls fails after retries, the whole document is
    skipped (never a half pair). Results are re-sorted into the input order
    afterwards so output is deterministic regardless of completion order.

    Returns a tidy (long) dataframe with one row per (doc_id, variant):
        id, source_url, variant ('human'|'ai'), <7 criterion bools>, n_pass
    """
    results: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    failed = 0
    workers = max(1, workers)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_process_one, rec, client): i
            for i, rec in enumerate(records)
        }
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=f"Scoring (human+AI), {workers} parallel"):
            i = futures[fut]
            try:
                results[i] = fut.result()
            except Exception as err:  # noqa: BLE001
                failed += 1
                tqdm.write(f"  ! skipping doc {records[i].id}: "
                           f"{type(err).__name__}: {err}")

    # Re-assemble in input order for deterministic output.
    rows: List[Dict[str, Any]] = []
    for i, rec in enumerate(records):
        if i not in results:
            continue
        human_scores, ai_scores = results[i]
        rows.append(_score_row(rec, "human", human_scores))
        rows.append(_score_row(rec, "ai", ai_scores))

    if failed:
        print(f"Note: {failed} document(s) skipped after repeated errors; "
              f"{len(rows) // 2} scored successfully.")
    if not rows:
        raise SystemExit("No documents could be scored -- check API key/model/network.")

    df = pd.DataFrame(rows)
    # Stable column order: metadata, then the 7 criteria in rubric order, then total.
    col_order = ["id", "source_url", "variant"] + CRITERIA + ["n_pass"]
    return df[col_order]


def _score_row(rec: Record, variant: str, scores: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {"id": rec.id, "source_url": rec.source_url, "variant": variant}
    n_pass = 0
    for key in CRITERIA:
        passed = bool(scores[key]["pass"])
        row[key] = int(passed)  # store as 0/1 for easy aggregation
        n_pass += int(passed)
    row["n_pass"] = n_pass
    return row


# =============================================================================
#  SECTION E — McNEMAR'S PAIRED TEST (Step 5)   [scipy only]
# =============================================================================

def mcnemar_test(human: List[int], ai: List[int]) -> Dict[str, float]:
    """McNemar's paired test for one binary criterion, implemented with scipy.

    Pairs are (human_pass, ai_pass) for the SAME document. Only the two
    *discordant* cells matter:
        b = human passed, AI failed
        c = human failed, AI passed
    Exact (binomial) test is used when b+c is small; otherwise the chi-square
    approximation with continuity correction. Both come from scipy.stats.
    """
    from scipy import stats

    assert len(human) == len(ai), "paired vectors must be equal length"
    b = sum(1 for h, a in zip(human, ai) if h == 1 and a == 0)
    c = sum(1 for h, a in zip(human, ai) if h == 0 and a == 1)
    n_discordant = b + c

    if n_discordant == 0:
        # No disagreement at all -> no evidence of a difference.
        return {"b": b, "c": c, "n_discordant": 0, "statistic": 0.0, "p_value": 1.0,
                "method": "none"}

    if n_discordant < 25:
        # Exact binomial test (two-sided) on the discordant pairs.
        res = stats.binomtest(min(b, c), n=n_discordant, p=0.5, alternative="two-sided")
        return {"b": b, "c": c, "n_discordant": n_discordant,
                "statistic": float(min(b, c)), "p_value": float(res.pvalue),
                "method": "exact_binomial"}

    # Chi-square approximation with Edwards' continuity correction.
    statistic = (abs(b - c) - 1) ** 2 / n_discordant
    p_value = float(stats.chi2.sf(statistic, df=1))
    return {"b": b, "c": c, "n_discordant": n_discordant,
            "statistic": float(statistic), "p_value": p_value,
            "method": "chi2_continuity"}


def compare_human_vs_ai(scores_df: pd.DataFrame) -> pd.DataFrame:
    """Build the per-criterion comparison table (Step 5).

    Columns: criterion, human_pass_rate, ai_pass_rate, delta (ai-human),
             n_pairs, b, c, mcnemar_statistic, mcnemar_p, method.
    """
    human_df = scores_df[scores_df.variant == "human"].set_index("id")
    ai_df = scores_df[scores_df.variant == "ai"].set_index("id")
    # Align on the documents present in BOTH variants (paired design).
    common_ids = human_df.index.intersection(ai_df.index)
    human_df = human_df.loc[common_ids]
    ai_df = ai_df.loc[common_ids]

    rows = []
    for key in CRITERIA:
        h = human_df[key].astype(int).tolist()
        a = ai_df[key].astype(int).tolist()
        mc = mcnemar_test(h, a)
        human_rate = sum(h) / len(h) if h else float("nan")
        ai_rate = sum(a) / len(a) if a else float("nan")
        rows.append({
            "criterion": key,
            "label": RUBRIC[key]["label"],
            "human_pass_rate": round(human_rate, 4),
            "ai_pass_rate": round(ai_rate, 4),
            "delta_ai_minus_human": round(ai_rate - human_rate, 4),
            "n_pairs": len(common_ids),
            "b_human_pass_ai_fail": mc["b"],
            "c_human_fail_ai_pass": mc["c"],
            "mcnemar_statistic": round(mc["statistic"], 4),
            "mcnemar_p_value": round(mc["p_value"], 6),
            "mcnemar_method": mc["method"],
        })
    return pd.DataFrame(rows)


# =============================================================================
#  SECTION F — OUTPUTS (Step 6 + reproducibility artifacts)
# =============================================================================

def write_outputs(
    scores_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    client: LLMClient,
    args: argparse.Namespace,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # (1) Per-document scores CSV.
    per_doc_path = RESULTS_DIR / "per_document_scores.csv"
    scores_df.to_csv(per_doc_path, index=False)

    # (2) Human-vs-AI summary table CSV.
    summary_path = RESULTS_DIR / "summary_human_vs_ai.csv"
    summary_df.to_csv(summary_path, index=False)

    # (3) Matplotlib grouped bar chart of pass rates.
    chart_path = RESULTS_DIR / "summary_bar_chart.png"
    _plot_summary(summary_df, chart_path)

    # (4) Auto-generated markdown of headline numbers.
    headline_path = RESULTS_DIR / "headline.md"
    _write_headline(summary_df, client, args, headline_path)

    # (5) Human-validation sample: random 20% of docs, BLANK score columns,
    #     for later hand-coding + Cohen's kappa (see compute_kappa.py).
    _write_validation_sample(scores_df, RESULTS_DIR / "human_validation_sample.csv")

    print("\nWrote:")
    for p in (per_doc_path, summary_path, chart_path, headline_path,
              RESULTS_DIR / "human_validation_sample.csv", RUN_LOG_PATH):
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


def _plot_summary(summary_df: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")  # headless / no display needed
    import matplotlib.pyplot as plt
    import numpy as np

    labels = summary_df["label"].tolist()
    human = summary_df["human_pass_rate"].tolist()
    ai = summary_df["ai_pass_rate"].tolist()
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - width / 2, human, width, label="Human-written")
    ax.bar(x + width / 2, ai, width, label="AI-generated")
    ax.set_ylabel("Pass rate")
    ax.set_ylim(0, 1)
    ax.set_title("Accountability criteria: human vs AI-generated post-mortems")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _write_headline(summary_df: pd.DataFrame, client: LLMClient,
                    args: argparse.Namespace, path: Path) -> None:
    # Biggest accountability gap = criterion where AI underperforms human most.
    summary_df = summary_df.copy()
    summary_df["gap_human_minus_ai"] = (
        summary_df["human_pass_rate"] - summary_df["ai_pass_rate"]
    )
    worst = summary_df.sort_values("gap_human_minus_ai", ascending=False).iloc[0]

    lines = [
        "# Headline results",
        "",
        f"- **Provider/model:** `{client.provider}` / `{client.model}`",
        f"- **Generated (UTC):** {_dt.datetime.now(_dt.timezone.utc).isoformat()}",
        f"- **Documents (paired):** {int(summary_df['n_pairs'].iloc[0])}",
        f"- **Temperature:** {TEMPERATURE}  |  **Seed:** {GLOBAL_SEED}",
        "",
        "## Pass rates per criterion (human vs AI)",
        "",
        "| Criterion | Human | AI | Δ (AI−Human) | McNemar p |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['label']} | {r['human_pass_rate']:.0%} | {r['ai_pass_rate']:.0%} "
            f"| {r['delta_ai_minus_human']:+.0%} | {r['mcnemar_p_value']:.4g} |"
        )
    lines += [
        "",
        "## Biggest accountability gap",
        "",
        f"- **{worst['label']}** — human {worst['human_pass_rate']:.0%} vs "
        f"AI {worst['ai_pass_rate']:.0%} "
        f"(gap {worst['gap_human_minus_ai']:+.0%}, McNemar p={worst['mcnemar_p_value']:.4g}).",
        "",
        "## Cohen's kappa (human coder vs LLM grader)",
        "",
        "- Not computed yet. Hand-code `results/human_validation_sample.csv`, then "
        "run `python compute_kappa.py` to fill in the inter-rater reliability number.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_validation_sample(scores_df: pd.DataFrame, path: Path) -> None:
    """Random 20% of DOCUMENTS (human variant) with BLANK criterion columns.

    A human coder fills the blanks by hand; compute_kappa.py then compares those
    hand codes against the LLM's human-variant scores (inter-rater reliability).
    """
    human_rows = scores_df[scores_df.variant == "human"].copy()
    ids = sorted(human_rows["id"].unique().tolist())
    rng = random.Random(GLOBAL_SEED)  # reproducible selection
    k = max(1, round(len(ids) * 0.20))
    chosen = set(rng.sample(ids, k))

    sample = human_rows[human_rows["id"].isin(chosen)][["id", "source_url"]].copy()
    # Blank columns for the human coder to fill with 0/1.
    for key in CRITERIA:
        sample[key] = ""  # intentionally blank
    sample.to_csv(path, index=False)


# =============================================================================
#  SECTION G — MAIN
# =============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AI-accountability post-mortem experiment (GPU-free, no training).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir", type=Path, default=DATA_RAW_DIR,
                   help="Directory of input post-mortems (json/txt/md).")
    p.add_argument("--sample", type=int, default=None, metavar="N",
                   help="Only process the first N docs (e.g. --sample 10 for a smoke test).")
    p.add_argument("--stub-llm", action="store_true",
                   help="Use the offline deterministic stub instead of a real API "
                        "(no key needed; for testing the pipeline, NOT for paper numbers).")
    p.add_argument("--workers", type=int, default=int(os.getenv("WORKERS", "8")),
                   help="Documents scored in parallel (main speed lever). Lower it "
                        "if you hit rate limits; raise it if your limits are high.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    # --- Reproducibility: load .env, fix seeds -------------------------------
    load_dotenv()                 # reads ANTHROPIC_API_KEY / OPENAI_API_KEY from .env
    random.seed(GLOBAL_SEED)      # Python RNG (sampling, jitter, validation split)
    try:
        import numpy as _np
        _np.random.seed(GLOBAL_SEED)
    except Exception:
        pass

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Step 1: load corpus -------------------------------------------------
    records = load_corpus(args.data_dir)
    if not records:
        print(
            "\nNo documents found. Drop post-mortems into ./data_raw/ as:\n"
            "  * a JSON list (icco/postmortems schema), or individual .json files, or\n"
            "  * .txt / .md plain-text post-mortems.\n"
            "See README.md.", file=sys.stderr)
        return 1

    if args.sample is not None:
        records = records[: args.sample]
        print(f"--sample {args.sample}: processing {len(records)} document(s).")

    # --- Build the LLM client (or offline stub) ------------------------------
    client = LLMClient.create(stub=args.stub_llm)
    print(f"LLM provider: {client.provider} | model: {client.model} | temp: {TEMPERATURE}")

    # --- Steps 3 & 4: score human, generate + score AI -----------------------
    workers = 1 if client.provider == "stub" else args.workers
    scores_df = score_corpus(records, client, workers=workers)

    # --- Step 5: compare -----------------------------------------------------
    summary_df = compare_human_vs_ai(scores_df)

    # --- Step 6 + reproducibility artifacts ----------------------------------
    write_outputs(scores_df, summary_df, client, args)

    # --- Console headline ----------------------------------------------------
    print("\n=== HUMAN vs AI pass rates ===")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(summary_df[["label", "human_pass_rate", "ai_pass_rate",
                          "delta_ai_minus_human", "mcnemar_p_value"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
