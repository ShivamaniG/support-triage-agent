"""Offline corpus ingestion.

Walks data/{claude,hackerrank,visa}/, parses each index.md into a section
taxonomy, then chunks every article by H2 heading, attaches metadata,
and embeds via gemini-embedding-001.

Outputs (gitignored):
  data/index/nav.json           - {company: {section: [article_paths]}}
  data/index/chunks.jsonl       - one chunk per line, with full metadata
  data/embeddings/embeddings.npy - (N_chunks, 3072) float32, L2-normalized

Run: python code/ingest.py
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
INDEX_DIR = DATA / "index"
EMB_DIR = DATA / "embeddings"

MODEL = "gemini-embedding-001"
COMPANIES = ["claude", "hackerrank", "visa"]
CHUNK_CHAR_CAP = 2000
MIN_CHUNK_CHARS = 40
EMBED_BATCH = 20
RELATED_HEADINGS = ("## Related Articles", "## See also", "## Related")


def read_text_safe(p: Path) -> str:
    """Read with Windows long-path support and CRLF normalization."""
    sp = str(p.resolve())
    if os.name == "nt" and len(sp) > 240 and not sp.startswith("\\\\?\\"):
        sp = "\\\\?\\" + sp
    with open(sp, encoding="utf-8") as f:
        return f.read().replace("\r\n", "\n").replace("\r", "\n")


def split_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text
    raw = text[4:end]
    body = text[end + 5:].lstrip()
    try:
        return (yaml.safe_load(raw) or {}), body
    except yaml.YAMLError:
        return {}, body


def parse_index(path: Path) -> dict[str, list[str]]:
    """Parse a company's index.md → {section_name: [relative_article_paths]}."""
    nav: dict[str, list[str]] = {}
    current = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            nav.setdefault(current, [])
        elif line.startswith("- [") and current is not None:
            m = re.search(r"\]\(([^)]+\.md)\)", line)
            if m:
                nav[current].append(m.group(1))
    return nav


def normalize_section(section: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", section.lower()).strip("_")
    return s or "general_support"


def remove_related_section(body: str) -> str:
    for h in RELATED_HEADINGS:
        idx = body.find(h)
        if idx != -1:
            body = body[:idx].rstrip()
    return body


def chunk_by_h2(body: str) -> list[tuple[str, str]]:
    """Split body by H2 markers. Returns list of (heading, full_text)."""
    parts = re.split(r"^## ", body, flags=re.MULTILINE)
    out = []
    intro = parts[0].strip()
    if intro:
        out.append(("", intro))
    for p in parts[1:]:
        if not p.strip():
            continue
        lines = p.split("\n", 1)
        heading = lines[0].strip()
        rest = (lines[1] if len(lines) > 1 else "").strip()
        if rest:
            out.append((heading, f"## {heading}\n\n{rest}"))
    return out


def split_long(text: str, cap: int = CHUNK_CHAR_CAP) -> list[str]:
    if len(text) <= cap:
        return [text]
    paras = text.split("\n\n")
    chunks: list[str] = []
    cur = ""
    for p in paras:
        # If a single paragraph itself exceeds cap, hard-split by chars
        if len(p) > cap:
            if cur:
                chunks.append(cur.strip())
                cur = ""
            for i in range(0, len(p), cap):
                chunks.append(p[i:i + cap])
        elif cur and len(cur) + len(p) + 2 > cap:
            chunks.append(cur.strip())
            cur = p
        else:
            cur = (cur + "\n\n" + p) if cur else p
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def build_nav(companies: list[str]) -> tuple[dict, dict[str, str]]:
    nav_per = {}
    path_to_section: dict[str, str] = {}
    for company in companies:
        idx = DATA / company / "index.md"
        if not idx.exists():
            print(f"  WARN: {company}/index.md missing")
            nav_per[company] = {}
            continue
        nav = parse_index(idx)
        nav_per[company] = nav
        for section, paths in nav.items():
            for p in paths:
                path_to_section[f"{company}/{p}"] = section
        n_sections = len(nav)
        n_articles = sum(len(v) for v in nav.values())
        print(f"  {company}: {n_sections} sections, {n_articles} articles in index.md")
    return nav_per, path_to_section


def build_chunks(path_to_section: dict[str, str]) -> tuple[list[dict], list[tuple[str, str]]]:
    chunks: list[dict] = []
    skipped: list[tuple[str, str]] = []
    per_company = {c: 0 for c in COMPANIES}

    for company in COMPANIES:
        for md_path in sorted((DATA / company).rglob("*.md")):
            if md_path.name == "index.md":
                continue
            try:
                rel_path = md_path.relative_to(DATA).as_posix()
                rel_to_company = "/".join(rel_path.split("/")[1:])
                lookup = f"{company}/{rel_to_company}"
                section = path_to_section.get(lookup, "Uncategorized")

                meta, body = split_frontmatter(read_text_safe(md_path))
                body = remove_related_section(body)

                title = meta.get("title", md_path.stem)
                article_id = str(meta.get("article_id", md_path.stem.split("-")[0]))
                source_url = meta.get("source_url", "")
                last_updated = meta.get("last_updated_iso", "")
                breadcrumbs = meta.get("breadcrumbs", []) or []
                product_area = normalize_section(section)

                h2 = chunk_by_h2(body)
                if not h2:
                    skipped.append((rel_path, "empty body"))
                    continue

                path_hash = hashlib.md5(rel_path.encode("utf-8")).hexdigest()[:6]
                for h_idx, (heading, ctext) in enumerate(h2):
                    for sub_idx, sub in enumerate(split_long(ctext)):
                        if len(sub) < MIN_CHUNK_CHARS:
                            continue
                        chunks.append({
                            "chunk_id": f"{company}__{article_id}__{path_hash}__h{h_idx}_{sub_idx}",
                            "company": company,
                            "section": section,
                            "product_area": product_area,
                            "article_id": article_id,
                            "title": title,
                            "source_url": source_url,
                            "last_updated_iso": last_updated,
                            "breadcrumbs": breadcrumbs,
                            "heading_path": [title] + ([heading] if heading else []),
                            "text": sub,
                            "rel_path": rel_path,
                        })
                        per_company[company] += 1
            except Exception as e:
                skipped.append((str(md_path), f"error: {e}"))

    print(f"  total chunks: {len(chunks)}")
    for c, n in per_company.items():
        print(f"    {c}: {n} chunks")
    if skipped:
        print(f"  skipped {len(skipped)} files (first 5):")
        for p, why in skipped[:5]:
            print(f"    - {p}: {why}")
    return chunks, skipped


def embed_chunks(chunks: list[dict]) -> np.ndarray:
    vecs: list[list[float]] = []
    n = len(chunks)
    t0 = time.time()
    n_calls = 0

    for start in range(0, n, EMBED_BATCH):
        batch = chunks[start:start + EMBED_BATCH]
        texts = [c["text"] for c in batch]

        for attempt in range(3):
            try:
                resp = client.models.embed_content(
                    model=MODEL,
                    contents=texts,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
                )
                for e in resp.embeddings:
                    vecs.append(e.values)
                n_calls += 1
                break
            except Exception as ex:
                if attempt == 2:
                    raise
                wait = 2 ** attempt
                print(f"    retry batch@{start} in {wait}s: {ex}")
                time.sleep(wait)

        done = min(start + EMBED_BATCH, n)
        if done % 200 < EMBED_BATCH:
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0
            eta = (n - done) / rate if rate > 0 else 0
            print(f"    [{done}/{n}] {rate:.0f} chunks/s, eta {eta:.0f}s")

    arr = np.array(vecs, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
    elapsed = time.time() - t0
    print(f"  embedded {n} chunks in {elapsed:.1f}s ({n_calls} API batches)")
    return arr


def main() -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    EMB_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] parsing index.md per company")
    nav_per, path_to_section = build_nav(COMPANIES)
    nav_path = INDEX_DIR / "nav.json"
    with nav_path.open("w", encoding="utf-8") as f:
        json.dump(nav_per, f, indent=2, ensure_ascii=False)
    print(f"  wrote {nav_path}")

    print("[2/3] chunking corpus")
    chunks, skipped = build_chunks(path_to_section)
    chunks_path = INDEX_DIR / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"  wrote {chunks_path}")

    print(f"[3/3] embedding {len(chunks)} chunks via {MODEL}")
    arr = embed_chunks(chunks)
    emb_path = EMB_DIR / "embeddings.npy"
    np.save(emb_path, arr)
    size_mb = emb_path.stat().st_size / 1024 / 1024
    print(f"  wrote {emb_path}  shape={arr.shape}  size={size_mb:.1f} MB")

    print("\nDONE.")
    print(f"  nav.json:        {nav_path}")
    print(f"  chunks.jsonl:    {chunks_path}  ({len(chunks)} chunks)")
    print(f"  embeddings.npy:  {emb_path}  ({arr.shape})")
    print(f"  skipped files:   {len(skipped)}")


if __name__ == "__main__":
    main()
