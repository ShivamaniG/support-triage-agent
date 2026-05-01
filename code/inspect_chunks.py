"""Chunk verification CLI — run this to manually validate ingest output.

Examples:
  python code/inspect_chunks.py                      # summary stats
  python code/inspect_chunks.py --random 3           # show 3 random chunks
  python code/inspect_chunks.py --company visa       # all visa chunks summary
  python code/inspect_chunks.py --chunk-id claude__7929293__h0_0
  python code/inspect_chunks.py --search "extra time"
  python code/inspect_chunks.py --check              # integrity checks
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT / "data" / "index" / "chunks.jsonl"
NAV_PATH = ROOT / "data" / "index" / "nav.json"
EMB_PATH = ROOT / "data" / "embeddings" / "embeddings.npy"


def load_chunks() -> list[dict]:
    if not CHUNKS_PATH.exists():
        raise SystemExit(f"chunks.jsonl not found at {CHUNKS_PATH}. Run code/ingest.py first.")
    return [json.loads(line) for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()]


def load_emb() -> np.ndarray:
    if not EMB_PATH.exists():
        raise SystemExit(f"embeddings.npy not found at {EMB_PATH}. Run code/ingest.py first.")
    return np.load(EMB_PATH)


def show_chunk(c: dict, full: bool = False) -> None:
    print("-" * 100)
    print(f"chunk_id:     {c['chunk_id']}")
    print(f"company:      {c['company']}")
    print(f"section:      {c['section']}")
    print(f"product_area: {c['product_area']}")
    print(f"article_id:   {c['article_id']}")
    print(f"title:        {c['title']}")
    print(f"heading_path: {' > '.join(c['heading_path'])}")
    print(f"source_url:   {c['source_url']}")
    print(f"last_updated: {c.get('last_updated_iso', '')}")
    print(f"rel_path:     {c['rel_path']}")
    print(f"text len:     {len(c['text'])} chars")
    if full:
        print("text:")
        print(c["text"])
    else:
        snippet = c["text"][:300].replace("\n", " ")
        print(f"text (300):   {snippet}...")


def cmd_summary(chunks: list[dict]) -> None:
    print(f"Total chunks: {len(chunks)}")
    by_company = Counter(c["company"] for c in chunks)
    by_section = Counter(c["section"] for c in chunks)
    by_article = Counter(c["article_id"] for c in chunks)
    text_lens = [len(c["text"]) for c in chunks]

    print("\nBy company:")
    for k, v in by_company.most_common():
        articles = len({c["article_id"] for c in chunks if c["company"] == k})
        print(f"  {k:<12} {v:>5} chunks across {articles} articles  (avg {v/max(articles,1):.1f} chunks/article)")

    print(f"\nUnique articles total: {len(by_article)}")
    print(f"Unique sections:       {len(by_section)}")

    print(f"\nText length distribution:")
    print(f"  min:    {min(text_lens):>5}")
    print(f"  median: {int(np.median(text_lens)):>5}")
    print(f"  mean:   {int(np.mean(text_lens)):>5}")
    print(f"  max:    {max(text_lens):>5}")
    print(f"  >2000:  {sum(1 for l in text_lens if l > 2000)} chunks (should be 0 - split_long enforces cap)")

    print(f"\nTop 10 sections by chunk count:")
    for sec, n in by_section.most_common(10):
        print(f"  {n:>5}  {sec}")

    if EMB_PATH.exists():
        emb = load_emb()
        print(f"\nEmbeddings: shape={emb.shape}, dtype={emb.dtype}")
        norms = np.linalg.norm(emb, axis=1)
        print(f"  norm min/mean/max: {norms.min():.4f} / {norms.mean():.4f} / {norms.max():.4f}  (should all be ~1.0)")
        if emb.shape[0] != len(chunks):
            print(f"  ⚠ MISMATCH: {emb.shape[0]} embeddings vs {len(chunks)} chunks")


def cmd_random(chunks: list[dict], n: int) -> None:
    random.seed()
    for c in random.sample(chunks, min(n, len(chunks))):
        show_chunk(c, full=True)


def cmd_company(chunks: list[dict], company: str) -> None:
    sub = [c for c in chunks if c["company"] == company]
    if not sub:
        print(f"No chunks for company={company!r}")
        return
    print(f"{len(sub)} chunks for {company}")
    sections = Counter(c["section"] for c in sub)
    print(f"  {len(sections)} sections:")
    for s, n in sections.most_common():
        print(f"    {n:>4}  {s}")


def cmd_chunk_id(chunks: list[dict], chunk_id: str) -> None:
    for c in chunks:
        if c["chunk_id"] == chunk_id:
            show_chunk(c, full=True)
            return
    print(f"chunk_id {chunk_id!r} not found")


def cmd_search(chunks: list[dict], query: str) -> None:
    pat = re.compile(re.escape(query), re.IGNORECASE)
    hits = [c for c in chunks if pat.search(c["text"]) or pat.search(c["title"])]
    print(f"{len(hits)} chunks match {query!r}")
    for c in hits[:10]:
        loc = next(iter(pat.finditer(c["text"])), None)
        ctx = ""
        if loc:
            s = max(0, loc.start() - 60)
            e = min(len(c["text"]), loc.end() + 60)
            ctx = c["text"][s:e].replace("\n", " ")
        print(f"  [{c['company']:<10}] {c['chunk_id']}  {c['title'][:50]}")
        if ctx:
            print(f"    ...{ctx}...")


def cmd_check(chunks: list[dict]) -> None:
    """Integrity checks. Prints PASS/FAIL per check."""
    issues: list[str] = []

    # 1. No empty text
    empties = [c for c in chunks if not c["text"].strip()]
    print(f"  [{'PASS' if not empties else 'FAIL'}] no empty text   ({len(empties)} empties)")

    # 2. No frontmatter leakage
    fm = [c for c in chunks if c["text"].lstrip().startswith("---")]
    print(f"  [{'PASS' if not fm else 'FAIL'}] no frontmatter leak  ({len(fm)} chunks start with ---)")

    # 3. No 'Related Articles' nav blocks
    rel = [c for c in chunks if "## Related Articles" in c["text"]]
    print(f"  [{'PASS' if not rel else 'FAIL'}] no Related Articles  ({len(rel)} chunks contain it)")

    # 4. All chunks under cap
    over = [c for c in chunks if len(c["text"]) > 2100]
    print(f"  [{'PASS' if not over else 'FAIL'}] all chunks <= ~2000 chars  ({len(over)} over cap)")

    # 5. All required metadata present
    required = {"chunk_id", "company", "section", "product_area", "article_id", "title", "text", "rel_path"}
    missing = [c for c in chunks if not required.issubset(c.keys())]
    print(f"  [{'PASS' if not missing else 'FAIL'}] required metadata present  ({len(missing)} chunks missing keys)")

    # 6. Unique chunk_ids
    ids = [c["chunk_id"] for c in chunks]
    dup = len(ids) - len(set(ids))
    print(f"  [{'PASS' if dup == 0 else 'FAIL'}] unique chunk_ids  ({dup} duplicates)")

    # 7. Embeddings count matches
    if EMB_PATH.exists():
        emb = load_emb()
        match = emb.shape[0] == len(chunks)
        print(f"  [{'PASS' if match else 'FAIL'}] embeddings rows = chunk count  ({emb.shape[0]} vs {len(chunks)})")
        norms = np.linalg.norm(emb, axis=1)
        normalized = bool((np.abs(norms - 1.0) < 1e-3).all())
        print(f"  [{'PASS' if normalized else 'FAIL'}] embeddings L2-normalized")
    else:
        print("  [SKIP] embeddings.npy not present")

    # 8. Index.md not in chunks
    idx_chunks = [c for c in chunks if c["rel_path"].endswith("index.md")]
    print(f"  [{'PASS' if not idx_chunks else 'FAIL'}] index.md excluded  ({len(idx_chunks)} index.md chunks)")

    # 9. nav.json article count vs chunk article count (sanity, not strict)
    if NAV_PATH.exists():
        nav = json.loads(NAV_PATH.read_text(encoding="utf-8"))
        nav_articles = sum(len(arts) for sects in nav.values() for arts in sects.values())
        chunked_articles = len({c["article_id"] for c in chunks})
        print(f"  [INFO] nav.json lists {nav_articles} articles; chunked {chunked_articles} unique article_ids")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--random", type=int, metavar="N", help="show N random chunks (default 3)")
    p.add_argument("--company", choices=["claude", "hackerrank", "visa"])
    p.add_argument("--chunk-id", help="show one chunk by id")
    p.add_argument("--search", help="grep text + title")
    p.add_argument("--check", action="store_true", help="run integrity checks")
    args = p.parse_args()

    chunks = load_chunks()

    if args.check:
        cmd_check(chunks)
    elif args.random is not None:
        cmd_random(chunks, args.random)
    elif args.company:
        cmd_company(chunks, args.company)
    elif args.chunk_id:
        cmd_chunk_id(chunks, args.chunk_id)
    elif args.search:
        cmd_search(chunks, args.search)
    else:
        cmd_summary(chunks)


if __name__ == "__main__":
    main()
