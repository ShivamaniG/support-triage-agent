"""Decision module — runs the gemini-2.5-flash structured-output call.

If top retrieval confidence < CONFIDENCE_THRESHOLD, escalate without LLM call.
"""
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import SYSTEM_PROMPT, build_decision_prompt
from schema import TicketDecision

load_dotenv()
_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

GEN_MODEL = "gemini-2.5-flash"
CONFIDENCE_THRESHOLD = 0.60
MAX_RETRIES = 3


def _escalate_decision(reason: str, pa: str = "general_support", rt: str = "product_issue") -> TicketDecision:
    return TicketDecision(
        status="escalated", request_type=rt, product_area=pa,
        response="Escalate to a human", justification=reason,
    )


def decide(ticket: dict, retrieved: list[dict]) -> TicketDecision:
    """Make the final decision on a ticket given retrieved evidence."""
    if not retrieved:
        return _escalate_decision("No retrievable evidence; escalating.")

    top_conf = retrieved[0]["sim"]
    if top_conf < CONFIDENCE_THRESHOLD:
        return _escalate_decision(
            f"Top retrieval confidence {top_conf:.2f} below threshold {CONFIDENCE_THRESHOLD}; escalating.",
            pa=retrieved[0].get("product_area", "general_support"),
        )

    prompt = build_decision_prompt(ticket, retrieved, top_conf)

    for attempt in range(MAX_RETRIES):
        try:
            resp = _client.models.generate_content(
                model=GEN_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0,
                    seed=42,
                    response_mime_type="application/json",
                    response_schema=TicketDecision,
                ),
            )
            return TicketDecision.model_validate_json(resp.text)
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                return _escalate_decision(
                    f"system error after {MAX_RETRIES} retries: {str(e)[:120]}",
                    rt="bug",
                )
            time.sleep(2 ** attempt)
    return _escalate_decision("unreachable")


def main():
    """Standalone demo: end-to-end on one ticket."""
    from retrieve import infer_company, retrieve

    ticket = {"subject": "", "issue": "Where can I export my conversations as JSON?", "company": "None"}
    print(f"Ticket: {ticket}\n")

    company = infer_company(f"{ticket['subject']} {ticket['issue']}", ticket["company"])
    print(f"inferred company: {company}")

    chunks = retrieve(f"{ticket['subject']} {ticket['issue']}", company, k=4)
    print(f"retrieved {len(chunks)} chunks (top sim={chunks[0]['sim']:.3f})")
    for i, c in enumerate(chunks, 1):
        print(f"  [{i}] {c['sim']:.3f}  {c['title'][:70]}")

    print(f"\ncalling {GEN_MODEL}...")
    decision = decide(ticket, chunks)
    print("\n=== DECISION ===")
    print(decision.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
