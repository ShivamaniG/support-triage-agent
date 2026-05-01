"""CLI entry — orchestrates gate -> retrieve -> decide -> write for every row.

Usage:
  python code/main.py --input support_tickets/support_tickets.csv \
                      --output support_tickets/output.csv \
                      [--trace data/index/trace.jsonl]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decide import decide
from gate import evaluate as gate_evaluate
from retrieve import infer_company, retrieve
from schema import TicketDecision

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACE = ROOT / "data" / "index" / "trace.jsonl"

OUTPUT_COLUMNS = [
    "issue", "subject", "company", "response",
    "product_area", "status", "request_type", "justification",
]


def process_row(row: dict, trace_writer) -> dict:
    ticket = {
        "subject": (row.get("Subject") or "").strip(),
        "issue": (row.get("Issue") or "").strip(),
        "company": (row.get("Company") or "None").strip() or "None",
    }

    trace: dict = {
        "issue_preview": ticket["issue"][:120],
        "subject": ticket["subject"][:80],
        "company_hint": ticket["company"],
    }

    gr = gate_evaluate(ticket)
    trace["gate_fired"] = gr.fired
    trace["gate_rule"] = gr.rule

    if gr.fired:
        decision = TicketDecision(**gr.decision)
        trace["path"] = "gate_short_circuit"
    else:
        text = f"{ticket['subject']} {ticket['issue']}".strip()
        company = infer_company(text, ticket["company"])
        trace["company_inferred"] = company

        chunks = retrieve(text, company, k=4)
        trace["chunks_retrieved"] = len(chunks)
        trace["top_chunk_ids"] = [c["chunk_id"] for c in chunks[:3]]
        trace["top_sims"] = [round(c["sim"], 3) for c in chunks[:3]]
        trace["top_titles"] = [c["title"][:80] for c in chunks[:3]]

        decision = decide(ticket, chunks)
        trace["path"] = "retrieve_then_llm" if chunks and chunks[0]["sim"] >= 0.60 else "low_conf_escalate"

    trace["decision"] = decision.model_dump()
    trace_writer.write(json.dumps(trace, ensure_ascii=False) + "\n")
    trace_writer.flush()

    return {
        "issue": ticket["issue"],
        "subject": ticket["subject"],
        "company": ticket["company"],
        "response": decision.response,
        "product_area": decision.product_area,
        "status": decision.status,
        "request_type": decision.request_type,
        "justification": decision.justification,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--trace", default=str(DEFAULT_TRACE))
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    trace_path = Path(args.trace)

    trace_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(in_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"Processing {len(rows)} tickets from {in_path}")
    print(f"  output: {out_path}")
    print(f"  trace:  {trace_path}\n")

    t_start = time.time()
    out_rows = []
    with open(trace_path, "w", encoding="utf-8") as tw:
        for i, row in enumerate(rows, 1):
            t0 = time.time()
            result = process_row(row, tw)
            dt = time.time() - t0
            preview = (result["subject"] + " | " + result["issue"])[:60].replace("\n", " ")
            print(f"  [{i:>2}/{len(rows)}] {result['status']:<10} {result['request_type']:<15} "
                  f"{result['product_area'][:24]:<24}  ({dt:>4.1f}s)  {preview!r}")
            out_rows.append(result)

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in out_rows:
            writer.writerow(row)

    elapsed = time.time() - t_start
    print(f"\nDONE in {elapsed:.1f}s")
    print(f"  wrote {len(out_rows)} rows to {out_path}")
    print(f"  trace: {trace_path}")


if __name__ == "__main__":
    main()
