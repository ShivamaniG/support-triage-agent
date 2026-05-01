"""Embedding sanity probe.

Tests gemini-embedding-001 retrieval on a 30-article slice of the corpus
against the 10 labeled queries from sample_support_tickets.csv.

Output: top-3 retrieval per query, cosine score, cross-corpus markers.
No commitment — does not write embeddings to disk.

Run: python code/test_embeddings.py
"""
import csv
import os
import random
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SAMPLES = ROOT / "support_tickets" / "sample_support_tickets.csv"

MODEL = "gemini-embedding-001"
ARTICLES_PER_COMPANY = 10
SEED = 42
COMPANIES = ["claude", "hackerrank", "visa"]
ARTICLE_CHAR_CAP = 2000


def strip_frontmatter(text: str) -> str:
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            return text[end + 5:].lstrip()
    return text


def sample_articles() -> list[dict]:
    random.seed(SEED)
    out = []
    for company in COMPANIES:
        files = [p for p in (DATA / company).rglob("*.md") if p.name != "index.md"]
        for path in random.sample(files, min(ARTICLES_PER_COMPANY, len(files))):
            body = strip_frontmatter(path.read_text(encoding="utf-8"))
            out.append({
                "company": company,
                "path": str(path.relative_to(ROOT)),
                "title": path.stem,
                "text": body[:ARTICLE_CHAR_CAP],
            })
    return out


def load_queries() -> list[dict]:
    out = []
    with open(SAMPLES, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            subject = (row.get("Subject") or "").strip()
            issue = (row.get("Issue") or "").strip()
            out.append({
                "text": f"{subject}\n\n{issue}".strip() if subject else issue,
                "company": (row.get("Company") or "None").strip() or "None",
                "expected_pa": (row.get("Product Area") or "").strip(),
                "expected_status": (row.get("Status") or "").strip(),
                "expected_rt": (row.get("Request Type") or "").strip(),
            })
    return out


def embed_one(text: str, task_type: str) -> list[float]:
    resp = client.models.embed_content(
        model=MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return resp.embeddings[0].values


def embed_all(texts: list[str], task_type: str) -> np.ndarray:
    vecs = [embed_one(t, task_type) for t in texts]
    arr = np.array(vecs, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
    return arr


def main() -> None:
    articles = sample_articles()
    queries = load_queries()
    print(f"Loaded {len(articles)} articles, {len(queries)} queries.")

    print(f"Embedding via {MODEL}...")
    docs = embed_all([a["text"] for a in articles], "RETRIEVAL_DOCUMENT")
    qs = embed_all([q["text"] for q in queries], "RETRIEVAL_QUERY")
    print(f"  docs={docs.shape}  queries={qs.shape}")

    print("\n" + "=" * 110)
    cross_misses = 0
    for i, q in enumerate(queries):
        sims = docs @ qs[i]
        top3 = np.argsort(-sims)[:3]
        preview = q["text"].replace("\n", " ")[:90]
        print(f"\n[Q{i+1:>2}] expect company={q['company']:<10} pa={q['expected_pa']:<22} "
              f"status={q['expected_status']:<10} rt={q['expected_rt']}")
        print(f"      query: {preview!r}")
        for rank, idx in enumerate(top3):
            a = articles[idx]
            same = a["company"].lower() == q["company"].lower()
            none_q = q["company"].lower() == "none"
            mark = "HIT" if same else ("---" if none_q else "MIS")
            if rank == 0 and not same and not none_q:
                cross_misses += 1
            print(f"        {mark} top{rank+1}  sim={sims[idx]:.3f}  "
                  f"[{a['company']:<10}] {a['title'][:80]}")
    print("\n" + "=" * 110)
    print(f"\nSummary: {cross_misses}/{len(queries)} top-1 retrievals were CROSS-CORPUS misses "
          f"(query company != top-1 company, where company is known).")
    print("Note: small slice (30 articles), so misses may be due to coverage gaps, not embedding quality.")


if __name__ == "__main__":
    main()
