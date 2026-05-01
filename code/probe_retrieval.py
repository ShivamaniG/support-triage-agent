"""Retrieval probe against the FULL ingested corpus.

Loads chunks.jsonl + embeddings.npy, embeds the 10 sample queries, and
shows top-3 retrieval per query with cross-corpus markers and confidence.

This is the Phase 1 acceptance check — run after ingest.py.

Run: python code/probe_retrieval.py
"""
import csv
import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "index" / "chunks.jsonl"
EMB = ROOT / "data" / "embeddings" / "embeddings.npy"
SAMPLES = ROOT / "support_tickets" / "sample_support_tickets.csv"

MODEL = "gemini-embedding-001"


def load_index() -> tuple[list[dict], np.ndarray]:
    chunks = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines()]
    emb = np.load(EMB)
    assert len(chunks) == emb.shape[0], "chunks/embeddings mismatch"
    return chunks, emb


def load_queries() -> list[dict]:
    out = []
    with open(SAMPLES, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            subj = (row.get("Subject") or "").strip()
            iss = (row.get("Issue") or "").strip()
            out.append({
                "text": f"{subj}\n\n{iss}".strip() if subj else iss,
                "company": (row.get("Company") or "None").strip() or "None",
                "expected_pa": (row.get("Product Area") or "").strip(),
                "expected_status": (row.get("Status") or "").strip(),
                "expected_rt": (row.get("Request Type") or "").strip(),
            })
    return out


def embed_query(text: str) -> np.ndarray:
    resp = client.models.embed_content(
        model=MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    v = np.array(resp.embeddings[0].values, dtype=np.float32)
    v /= np.linalg.norm(v) + 1e-9
    return v


def main() -> None:
    chunks, emb = load_index()
    queries = load_queries()
    print(f"Loaded {len(chunks)} chunks, {len(queries)} queries")
    print(f"Embedding dim: {emb.shape[1]}")

    print("\n" + "=" * 110)
    cross_misses = 0
    weak_top1 = 0
    for i, q in enumerate(queries):
        qv = embed_query(q["text"])
        sims = emb @ qv
        top3 = np.argsort(-sims)[:3]
        preview = q["text"].replace("\n", " ")[:90]
        print(f"\n[Q{i+1:>2}] expect company={q['company']:<10} pa={q['expected_pa']:<22} "
              f"status={q['expected_status']:<10} rt={q['expected_rt']}")
        print(f"      query: {preview!r}")
        for rank, idx in enumerate(top3):
            c = chunks[idx]
            same = c["company"].lower() == q["company"].lower()
            none_q = q["company"].lower() == "none"
            mark = "HIT" if same else ("---" if none_q else "MIS")
            if rank == 0:
                if not same and not none_q:
                    cross_misses += 1
                if sims[idx] < 0.65:
                    weak_top1 += 1
            heading = " > ".join(c["heading_path"])[:70]
            print(f"        {mark} top{rank+1}  sim={sims[idx]:.3f}  "
                  f"[{c['company']:<10}] {heading}")
            print(f"              section={c['section'][:60]:<60} pa={c['product_area']}")
    print("\n" + "=" * 110)
    print(f"\nSummary:")
    print(f"  cross-corpus top-1 misses: {cross_misses}/{len(queries)}")
    print(f"  weak top-1 (<0.65):        {weak_top1}/{len(queries)}")
    print(f"  threshold 0.60: queries that would escalate without grounded answer: ", end="")
    qs_below = sum(1 for q in queries if (emb @ embed_query(q["text"])).max() < 0.60)
    print(f"{qs_below}/{len(queries)}")


if __name__ == "__main__":
    main()
