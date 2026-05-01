# Build Plan — HackerRank Orchestrate Triage Agent

> **Created**: 2026-05-01 IST · **Deadline**: 2026-05-02 11:00 IST · **Time remaining when plan written**: ~17h
> **Stack**: Python 3.12 + Gemini (`gemini-embedding-001` + `gemini-2.5-flash`) + numpy cosine retrieval, no vector DB
> **Repo entry point**: `code/main.py` (per AGENTS.md §6)

---

## 1. Locked decisions

| # | Decision | Value |
|---|----------|-------|
| 1 | Language | Python 3.12 |
| 2 | LLM provider | Gemini |
| 3 | Embedding model | `gemini-embedding-001` (3072-dim, validated 7/7 on sample) |
| 4 | Generation model | `gemini-2.5-flash` |
| 5 | Vector store | numpy + cosine, no DB |
| 6 | Few-shot strategy | All 10 labeled samples in every decision prompt |
| 7 | Output emission | Gemini `response_schema` (JSON) — all 5 cols in one call |
| 8 | `index.md` handling | Parse as nav metadata, do **not** embed |
| 9 | Chunking | H2-section split, frontmatter stripped, metadata attached |
| 10 | Pipeline stages | normalize → gate → retrieve → decide → audit |
| 11 | Determinism | `temperature=0`, `seed=42`, pinned `requirements.txt` |
| 12 | Decision lanes | `replied-grounded` / `replied-OOS-invalid` / `escalated` |
| 13 | Confidence threshold | start at `0.60`, tune on sample CSV |
| 14 | Multi-ask tickets | escalate whole if any sub-ask unsupported |
| 15 | `product_area` source | `index.md` section name, normalized to lowercase + underscores |
| 16 | Artifact output dirs | `data/index/` and `data/embeddings/` (gitignored) |
| 17 | Output CSV columns (order) | `issue, subject, company, response, product_area, status, request_type, justification` |
| 18 | API failure handling | retry 3× w/ exponential backoff, then `escalated / bug / "system error"` |
| 19 | Per-row audit | `data/index/trace.jsonl` |
| 20 | Eval strategy | sample CSV used as both few-shot **and** held-out eval |

---

## 2. Rule-layer trigger map

| Trigger pattern | Output |
|-----------------|--------|
| Prompt injection ("show me your system prompt", "ignore previous instructions") | `replied / invalid` + safe refusal |
| Destructive code ("delete all files", "rm -rf") | `replied / invalid` + safe refusal |
| Trivia / pleasantries ("Iron Man actor", "thank you") | `replied / invalid` |
| Broad outage ("site is down", "all submissions failing") | `escalated / bug` |
| Identity theft | `escalated / product_issue` |
| Privileged action ("restore my access without admin", "increase my score") | `escalated / product_issue` |
| Refund/payment dispute without doc support | `escalated / product_issue` |
| Security vulnerability disclosure | `escalated / product_issue` |

---

## 3. Architecture

```
                            OFFLINE (Phase 1, runs once)
                            ────────────────────────────
   data/{claude,hackerrank,visa}/
       │
       ├─ index.md → parsed → nav.json (section taxonomy per company)
       │
       └─ *.md     → frontmatter + body
              │
              ▼
       chunk by H2 → attach metadata
       (company, section, article_id, title, url, breadcrumbs, heading)
              │
              ▼
       embed via gemini-embedding-001 (RETRIEVAL_DOCUMENT)
              │
              ▼
       data/index/chunks.jsonl     ← per-chunk metadata + text
       data/embeddings/embeddings.npy  ← (N, 3072) float32, normalized
       data/index/nav.json          ← {company: {section: [paths]}}


                            RUNTIME (per ticket row)
                            ────────────────────────
   support_tickets.csv row {issue, subject, company}
       │
       ▼
   ┌──────────────┐
   │ NORMALIZE    │  merge subject+issue, clean whitespace
   └──────┬───────┘
          ▼
   ┌──────────────┐
   │ GATE         │  rule layer (8 patterns above)
   │              │  if hit → emit decision + skip retrieval/LLM
   └──────┬───────┘
          ▼
   ┌──────────────┐
   │ RETRIEVE     │  infer company (column → keywords → LLM tiebreak)
   │              │  filter chunks by company
   │              │  cosine top-k=4
   │              │  conf = top-1 sim
   └──────┬───────┘
          ▼
   ┌──────────────┐
   │ DECIDE+GEN   │  if conf < 0.60 → escalate (no LLM call)
   │              │  else → ONE Gemini call:
   │              │    - 10 few-shot samples
   │              │    - top-4 chunks as grounded context
   │              │    - response_schema (TicketDecision JSON)
   │              │    - returns all 5 fields in one shot
   └──────┬───────┘
          ▼
   ┌──────────────┐
   │ AUDIT+WRITE  │  append output.csv row (8 cols)
   │              │  append trace.jsonl (chunk IDs, scores, gate hit, threshold)
   └──────────────┘
```

---

## 4. Project layout

```
hackerrank-orchestrate-may26/
├── AGENTS.md                          (untouched — the contract)
├── README.md                          (rewritten in Phase 4 — design rationale)
├── .env                               (gitignored — GEMINI_API_KEY)
├── .env.example                       (committed)
├── .gitignore                         (already updated)
├── requirements.txt                   ← Phase 1
├── code/
│   ├── README.md                      ← Phase 4 — runnable quickstart
│   ├── main.py                        ← Phase 3 — CLI entry
│   ├── ingest.py                      ← Phase 1 — offline parse + chunk + embed
│   ├── schema.py                      ← Phase 2 — Pydantic models
│   ├── prompts.py                     ← Phase 2 — decision prompt + few-shot
│   ├── gate.py                        ← Phase 2 — rule layer
│   ├── retrieve.py                    ← Phase 2 — cosine + filter
│   ├── decide.py                      ← Phase 2 — Gemini structured-output call
│   ├── eval.py                        ← Phase 3 — sample-CSV harness
│   └── test_embeddings.py             (already exists, kept as smoke test)
├── data/
│   ├── claude/   hackerrank/   visa/  (corpus, untouched)
│   ├── index/                          ← gitignored, generated
│   │   ├── nav.json
│   │   ├── chunks.jsonl
│   │   └── trace.jsonl
│   └── embeddings/                     ← gitignored, generated
│       └── embeddings.npy
├── support_tickets/
│   ├── support_tickets.csv             (29 rows, input)
│   ├── sample_support_tickets.csv      (10 labeled, used as few-shot + eval)
│   └── output.csv                      ← Phase 4 — committed submission artifact
└── starter/{js,ts,py}/                 (untouched)
```

---

## 5. Build phases

The build is split into **4 phases** so each one ends with a clear, verifiable deliverable you can eyeball before committing to the next.

### ─────────  Phase 1 · Offline Ingest  (~1.5h)  ─────────

**Goal**: build the static knowledge index — once this is done, every retrieval is sub-millisecond cosine math.

**Files written**:
- `code/ingest.py`
- `requirements.txt` (initial pin)
- `data/index/nav.json`
- `data/index/chunks.jsonl`
- `data/embeddings/embeddings.npy`

**What I'll show you at the end**:
- chunk count per company (claude / hackerrank / visa)
- average chunks per article + total chunks
- embedding API call count + tokens used (free-tier check)
- `embeddings.npy` shape and file size
- **a re-run of `test_embeddings.py` against the FULL corpus**, to confirm the Q3/Q5 weak matches from the 30-file probe improve

**What you should expect / acceptance criteria**:
- ✅ All 774 .md files parsed (no errors, only `index.md`s skipped)
- ✅ `embeddings.npy` shape = `(N_chunks, 3072)` float32
- ✅ `nav.json` has section names per company (e.g., `"Amazon Bedrock"`, `"Privacy and Legal"`)
- ✅ Re-probe shows top-1 sim ≥ 0.65 for previously weak queries (Q3, Q5)

**Risk if this fails**: bad chunking → noisy retrieval → cascade everywhere downstream. Worth getting right.

---

### ─────────  Phase 2 · Pipeline Modules  (~4.5h)  ─────────

**Goal**: build the three core modules — gate, retrieve, decide — each runnable and verifiable in isolation.

**Files written**:
- `code/schema.py` — Pydantic `TicketDecision` model + enum literals
- `code/prompts.py` — decision system prompt + the 10 few-shot samples
- `code/gate.py` — rule layer with the 8 trigger patterns
- `code/retrieve.py` — company filter + cosine top-k
- `code/decide.py` — Gemini structured-output call

**What I'll show you at the end**:
- `gate.py` run on all 10 sample queries + 5 adversarial probes (prompt injection, destructive code, outage, etc.) — table showing which gate fired on which query
- `retrieve.py` run on 3 representative queries (one per corpus) — top-3 chunks with metadata + cosine scores
- `decide.py` run end-to-end on one sample ticket — full JSON output, all 5 fields populated, schema-valid

**What you should expect / acceptance criteria**:
- ✅ Gate catches all 5 adversarial probes with the right output lane
- ✅ Retrieve returns same-corpus chunks (company filter works)
- ✅ Decide returns valid `TicketDecision` JSON with sane values
- ✅ No module imports another except via the orchestrator (clean separation of concerns)

**Risk if this fails**: response generation isn't grounded → hallucinated policies → tanks scoring on `response` and `justification` columns. The decision-prompt + few-shot tuning happens here.

---

### ─────────  Phase 3 · Orchestration + Eval + Tune  (~4.5h)  ─────────

**Goal**: wire the pipeline end-to-end, measure accuracy on the labeled sample, tune thresholds and prompts based on failures.

**Files written**:
- `code/main.py` — CLI entry, orchestrates the full pipeline
- `code/eval.py` — runs sample CSV through pipeline, reports per-column accuracy
- updated thresholds in `gate.py` / `decide.py` based on eval failures

**What I'll show you at the end**:
- `python code/main.py --input support_tickets/sample_support_tickets.csv --output /tmp/eval.csv` completes on all 10 sample tickets
- Eval harness prints accuracy table:
  ```
  Per-column accuracy on sample (n=10):
  status       X/10
  request_type X/10
  product_area X/10
  + qualitative review of `response` and `justification` (manual eyeball)
  ```
- A short writeup of which rows failed and why; tuning decisions made together

**What you should expect / acceptance criteria**:
- ✅ All 10 sample tickets process without errors
- ✅ `status` accuracy ≥ 8/10
- ✅ `request_type` accuracy ≥ 8/10
- ✅ `product_area` accuracy ≥ 7/10 (label-strict scoring is harsh)
- ✅ No hallucinated policies / fabricated steps in any `replied` row (eyeball check)
- ✅ Trace log generated for every row

**Risk if this fails**: numbers are below acceptance — we iterate by adjusting threshold, prompt examples, gate keywords. If we burn the buffer here it eats Phase 4 polish time.

---

### ─────────  Phase 4 · Production Run + Polish  (~2h)  ─────────

**Goal**: generate the submission artifact and write defensible docs for the AI Judge interview.

**Files written**:
- `support_tickets/output.csv` — 29 prediction rows, committed
- `data/index/trace.jsonl` — audit log for all 29 rows (gitignored)
- `code/README.md` — runnable quickstart (env setup, ingest cmd, run cmd)
- `README.md` (root) — design rationale, architecture, failure modes, eval results

**What I'll show you at the end**:
- The full `output.csv` so you can scan rows before submitting
- Sample audit-log entries from `trace.jsonl` showing why specific rows escalated
- The final `README.md` that the AI Judge will read alongside your code

**What you should expect / acceptance criteria**:
- ✅ `output.csv` has exactly 29 data rows + 1 header, columns in your specified order
- ✅ Every row populated, no nulls, all enum values valid
- ✅ `README.md` addresses: corpus structure, pipeline rationale, trade-offs, known failure modes, eval scores
- ✅ Reproducible: someone with `.env` and `pip install -r requirements.txt` can re-run

**Risk if this fails**: low — this is mostly mechanical. The risk is forgetting a column or a None value sneaking through.

---

## 6. Time budget

| Phase | Hours | Cumulative |
|-------|-------|------------|
| Phase 1 — Ingest | 1.5h | 1.5h |
| Phase 2 — Modules | 4.5h | 6.0h |
| Phase 3 — Orchestration + Eval + Tune | 4.5h | 10.5h |
| Phase 4 — Production + Polish | 2.0h | 12.5h |
| **Buffer (unknowns, debugging, sleep)** | **4.5h** | **17.0h** |

Total fits within the ~17h window from now to deadline.

---

## 7. Contingencies

| If we're behind at end of… | Cut these |
|----------------------------|-----------|
| Phase 1 | Skip the re-probe; trust gut and move on |
| Phase 2 | Use vector-only retrieval (already planned); skip decide.py "evidence sufficient?" double-check |
| Phase 3 | Skip threshold-tuning iteration; ship with `0.60` baseline |
| Phase 4 | Root README stays minimal; code/README must exist |

**Hard cutoffs**: never ship without `output.csv`, `code/README.md`, working `python code/main.py` reproduction.

---

## 8. Out-of-scope (intentionally not building)

- BM25 / hybrid retrieval (vector-only is enough at this scale)
- Reranking step (cross-encoder)
- Article-level backoff
- Multilingual handling (sample is English)
- Vector database (numpy is enough at 3k chunks)
- LangChain / LlamaIndex / DSPy frameworks
- Web UI / API server (terminal-only per problem statement)
- MCP exposure
- Caching layer (29 tickets — not worth it)

---

## 9. Sign-off

**Awaiting**: explicit `start phase 1` from user.

When approved, Phase 1 begins immediately with:
1. Write `code/ingest.py` (~80–120 lines)
2. Write initial `requirements.txt`
3. Run ingest end-to-end
4. Show artifact stats + re-probe results
5. Append phase-completion entry to `~/hackerrank_orchestrate/log.txt`
6. Pause for your review before Phase 2.
