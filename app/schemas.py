from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from dataclasses import dataclass


@dataclass
class Chunk:
    source_id: str
    path: str
    chunk_index: int
    text: str


class RunStatus(str, Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"


class SourceRef(BaseModel):
    source_id: str
    path: str
    chunk_index: int
    char_start: int
    char_end: int
    score: float = 0.0


class StructuredFact(BaseModel):
    company: Optional[str] = None
    metric: str
    period: Optional[str] = None
    value: Optional[str] = None
    unit: Optional[str] = None
    source_refs: List[SourceRef] = Field(default_factory=list)


class ValidatorMessage(BaseModel):
    level: str
    code: str
    message: str
    details: Dict[str, Any] = Field(default_factory=dict)


class AnswerPayload(BaseModel):
    question: str
    answer_text: str
    facts: List[StructuredFact]
    validations: List[ValidatorMessage] = Field(default_factory=list)


class CreateRunRequest(BaseModel):
    question: str


class CreateRunResponse(BaseModel):
    id: str
    status: RunStatus


class RunStatusResponse(BaseModel):
    id: str
    status: RunStatus
    last_node: Optional[str] = None


class AnswerResponse(BaseModel):
    id: str
    status: RunStatus
    answer: Optional[AnswerPayload] = None

