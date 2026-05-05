"""Retrieval module — company-filtered cosine top-k against the prebuilt index.

Loads chunks.jsonl + embeddings.npy on first call (cached).
"""
import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT / "data" / "index" / "chunks.jsonl"
EMB_PATH = ROOT / "data" / "embeddings" / "embeddings.npy"

EMB_MODEL = "gemini-embedding-001"
COMPANIES = ("claude", "hackerrank", "visa")

_chunks: list[dict] = []
_emb: Optional[np.ndarray] = None
_company_masks: dict[str, np.ndarray] = {}


def _load() -> None:
    global _chunks, _emb, _company_masks
    if _chunks:
        return
    if not CHUNKS_PATH.exists() or not EMB_PATH.exists():
        raise SystemExit("index missing; run `python code/ingest.py` first")

    _chunks = [json.loads(l) for l in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()]
    _emb = np.load(EMB_PATH)
    assert _emb.shape[0] == len(_chunks), "chunks/embeddings mismatch"
    for c in COMPANIES:
        _company_masks[c] = np.array([ch["company"] == c for ch in _chunks])


def infer_company(text: str, hint: str = "") -> Optional[str]:
    """Resolve company from optional column hint + ticket text.

    Uses an ML-based zero-shot classifier (Gemini 2.5 Flash) instead of keywords.
    Returns one of ('claude', 'hackerrank', 'visa') or None if ambiguous.
    """
    h = (hint or "").strip().lower()
    if h in COMPANIES:
        return h

    # ML-based classification using gemini-2.5-flash
    # This provides better generalization than keyword matching.
    for attempt in range(3):
        try:
            resp = _client.models.generate_content(
                model="gemini-2.5-flash",
                contents=(
                    "You are an expert support ticket classifier. Your task is to identify which company "
                    "a support ticket is directed to. The possible companies are: HackerRank, Claude, or Visa.\n\n"
                    "Company Context:\n"
                    "- HackerRank: Handles coding assessments, technical interviews, and developer hiring.\n"
                    "- Claude: An AI assistant by Anthropic. Handles chat-based queries and AI model behavior.\n"
                    "- Visa: A global payments technology company. Handles credit cards, merchant issues, and transactions.\n\n"
                    f"Ticket Content: {text[:500]}\n\n"
                    "Instructions: Return ONLY the name of the company (HackerRank, Claude, or Visa). "
                    "If it is impossible to tell or the content is unrelated, return 'None'."
                ),
                config=types.GenerateContentConfig(
                    temperature=0,
                    seed=42,
                ),
            )
            prediction = resp.text.strip().lower()
            for c in COMPANIES:
                if c in prediction:
                    return c
            return None
        except Exception as e:
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                time.sleep(15 * (attempt + 1))
                continue
            # Log error but return None as fallback
            return None

    return None


def embed_query(text: str) -> np.ndarray:
    resp = _client.models.embed_content(
        model=EMB_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    v = np.array(resp.embeddings[0].values, dtype=np.float32)
    v /= np.linalg.norm(v) + 1e-9
    return v


def retrieve(query: str, company: Optional[str], k: int = 4) -> list[dict]:
    """Top-k chunks (filtered by company if specified) sorted by sim desc.

    Each result has all chunk metadata + 'sim' float.
    """
    _load()
    qv = embed_query(query)
    sims = _emb @ qv

    if company in _company_masks:
        sims = np.where(_company_masks[company], sims, -2.0)

    top_idx = np.argsort(-sims)[:k]
    out = []
    for idx in top_idx:
        if sims[idx] < -1.5:
            break
        c = dict(_chunks[idx])
        c["sim"] = float(sims[idx])
        out.append(c)
    return out


def main():
    """Standalone demo: 4 representative queries with company filter."""
    cases = [
        ("I lost my visa card in India, need to report stolen", "Visa"),
        ("How do I add extra time accommodation for a candidate", "HackerRank"),
        ("My claude conversation has private info I want to delete", "Claude"),
        ("site is down everything is broken", ""),
    ]
    for query, hint in cases:
        inferred = infer_company(query, hint)
        print(f"\nquery:    {query!r}")
        print(f"hint:     {hint!r}  ->  inferred: {inferred}")
        try:
            results = retrieve(query, inferred, k=3)
            for i, r in enumerate(results, 1):
                heading = " > ".join(r["heading_path"])[:80]
                print(f"  [{i}] sim={r['sim']:.3f}  [{r['company']:<10}] {heading}")
                print(f"      section={r['section'][:60]}")
        except SystemExit:
            print("  (retrieval skipped: index missing)")


if __name__ == "__main__":
    main()
