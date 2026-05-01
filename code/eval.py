"""Eval harness — compare predictions against the labeled sample CSV.

Usage:
  python code/main.py --input support_tickets/sample_support_tickets.csv \
                      --output data/index/eval_predictions.csv
  python code/eval.py --predictions data/index/eval_predictions.csv
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "support_tickets" / "sample_support_tickets.csv"


def _norm(s: str) -> str:
    return (s or "").strip().lower()


def load_expected() -> list[dict]:
    out = []
    with open(SAMPLES, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append({
                "issue": (row.get("Issue") or "").strip(),
                "subject": (row.get("Subject") or "").strip(),
                "company": (row.get("Company") or "None").strip() or "None",
                "status": _norm(row.get("Status")),
                "request_type": _norm(row.get("Request Type")),
                "product_area": _norm(row.get("Product Area")),
                "response": (row.get("Response") or "").strip(),
            })
    return out


def load_predictions(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append({
                "issue": (row.get("issue") or "").strip(),
                "status": _norm(row.get("status")),
                "request_type": _norm(row.get("request_type")),
                "product_area": _norm(row.get("product_area")),
                "response": (row.get("response") or "").strip(),
                "justification": (row.get("justification") or "").strip(),
            })
    return out


def compare(expected: list[dict], pred: list[dict]) -> None:
    n = min(len(expected), len(pred))
    if len(expected) != len(pred):
        print(f"WARN: row count mismatch (expected={len(expected)}, predictions={len(pred)})")

    cols = ["status", "request_type", "product_area"]
    correct = {c: 0 for c in cols}
    misses = {c: [] for c in cols}

    for i in range(n):
        e, p = expected[i], pred[i]
        for c in cols:
            if e[c] == p[c]:
                correct[c] += 1
            else:
                misses[c].append((i + 1, e[c], p[c]))

    print("\n" + "=" * 70)
    print(f"Per-column accuracy on {n} labeled samples")
    print("=" * 70)
    for c in cols:
        pct = 100 * correct[c] / n if n else 0
        bar = "#" * int(pct / 5)
        print(f"  {c:<14} {correct[c]:>2}/{n}  ({pct:>4.0f}%)  {bar}")

    print("\n" + "=" * 70)
    print("Misses (per column)")
    print("=" * 70)
    any_miss = False
    for c in cols:
        if not misses[c]:
            continue
        any_miss = True
        print(f"\n  [{c}]")
        for row_idx, exp, got in misses[c]:
            preview = expected[row_idx - 1]["issue"][:60].replace("\n", " ")
            print(f"    Q{row_idx:>2}: expected={exp!r}  got={got!r}   | {preview!r}")
    if not any_miss:
        print("  none — perfect column match")

    print("\n" + "=" * 70)
    print("Replied responses — eyeball for hallucinated steps / fabricated content")
    print("=" * 70)
    for i in range(n):
        p = pred[i]
        if p["status"] != "replied":
            continue
        preview = p["response"][:160].replace("\n", " | ")
        print(f"\n  Q{i+1}: {preview}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    args = ap.parse_args()

    expected = load_expected()
    pred = load_predictions(Path(args.predictions))
    print(f"Comparing {len(pred)} predictions against {len(expected)} labeled samples")
    compare(expected, pred)


if __name__ == "__main__":
    main()
