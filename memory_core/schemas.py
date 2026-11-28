"""Pydantic schemas for memory facts, ingestion, and responses."""
from __future__ import annotations

from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class FactItem(BaseModel):
    """An individual extracted or updated memory fact."""
    entity: str = Field(description="Primary entity or topic (e.g. Priya's Engagement, Locker 214, Gym Routine, Dentist)")
    fact_type: Literal["event", "preference", "relationship", "todo", "routine", "personal", "work"] = Field(
        description="Type of fact"
    )
    summary: str = Field(description="Precise, standalone summary of the fact")
    context_or_reason: Optional[str] = Field(
        default=None,
        description="Why was this created or updated, or what triggered it (e.g. flight booked for engagement; Mom called)"
    )
    location: Optional[str] = Field(
        default=None,
        description="Location name/city if mentioned (e.g. 'Jaipur', 'Indiranagar', 'HSR Layout'), else null"
    )
    out_of_town: bool = Field(
        default=False,
        description="True if this fact represents the user traveling or being out of their home town/city"
    )
    importance: Literal["HIGH", "MEDIUM", "LOW"] = Field(
        default="MEDIUM",
        description="Salience/priority level"
    )
    date_referenced: Optional[str] = Field(
        default=None,
        description="Target date if applicable (YYYY-MM-DD or ISO string)"
    )
    speaker: str = Field(
        default="user",
        description="Who said or originated this (e.g. 'user', 'mom', '@kavya', '@nikhil')"
    )


class IngestionExtraction(BaseModel):
    """Output structure from LLM extraction on new messages."""
    new_facts: List[FactItem] = Field(default_factory=list, description="List of newly established facts")
    superseded_entity_keywords: List[str] = Field(
        default_factory=list,
        description="Keywords or entity names whose prior facts are no longer true and should be marked SUPERSEDED"
    )
    cancelled_entity_keywords: List[str] = Field(
        default_factory=list,
        description="Keywords or entity names of events or plans that got cancelled (e.g. dinner cancelled)"
    )
    cancellation_reason: Optional[str] = Field(
        default=None,
        description="Reason why the event or plan was cancelled"
    )
    forgotten_keywords: List[str] = Field(
        default_factory=list,
        description="Entities or topics the user explicitly asked to forget (e.g. 'Zentrix', 'job offer')"
    )


class EvidenceItem(BaseModel):
    message_id: str
    text: str


class AnswerResponse(BaseModel):
    answer: str
    evidence: List[EvidenceItem] = Field(default_factory=list)
    trace: List[str] = Field(default_factory=list)


class ActResponse(BaseModel):
    reply: str
    trace: List[str] = Field(default_factory=list)
