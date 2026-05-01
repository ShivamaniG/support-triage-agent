"""Output schema and types for the triage agent."""
from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["replied", "escalated"]
RequestType = Literal["product_issue", "feature_request", "bug", "invalid"]


class TicketDecision(BaseModel):
    """The 5 fields the agent must emit per ticket. Maps to output.csv columns."""

    status: Status = Field(..., description="replied or escalated")
    request_type: RequestType = Field(
        ..., description="product_issue | feature_request | bug | invalid"
    )
    product_area: str = Field(
        ..., description="snake_case section identifier from the corpus, e.g. 'screen', 'privacy', 'travel_support'"
    )
    response: str = Field(
        ..., description="user-facing reply (corpus-grounded for replied, 'Escalate to a human' for escalated)"
    )
    justification: str = Field(
        ..., description="brief internal explanation of the decision; cite article titles when grounded"
    )
