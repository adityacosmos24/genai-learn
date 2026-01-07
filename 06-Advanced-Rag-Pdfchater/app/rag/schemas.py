from typing import List, Optional
from pydantic import BaseModel, Field


# -----------------------------
# Upload PDF
# -----------------------------

class UploadPDFResponse(BaseModel):
    document_id: str = Field(..., description="Unique ID for the uploaded PDF")
    filename: str = Field(..., description="Original PDF filename")
    status: str = Field(default="indexed", description="Indexing status")


# -----------------------------
# Chat Request
# -----------------------------

class ChatRequest(BaseModel):
    query: str = Field(..., description="User question")
    document_id: str = Field(..., description="PDF document ID to query")
    top_k: Optional[int] = Field(default=5, description="Number of chunks to retrieve")


# -----------------------------
# Reference / Citation
# -----------------------------

class ReferenceChunk(BaseModel):
    page_number: int = Field(..., description="Page number in the PDF")
    source: str = Field(..., description="PDF file path or name")
    quote: str = Field(..., description="Exact text snippet used for the answer")


# -----------------------------
# Structured LLM Output
# -----------------------------

class StructuredAnswer(BaseModel):
    answer: str = Field(..., description="Direct answer to the question")
    key_points: List[str] = Field(
        default_factory=list,
        description="Bullet-point summary from the document"
    )
    references: List[ReferenceChunk] = Field(
        default_factory=list,
        description="Citations from the PDF"
    )
    confidence: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
        description="Model confidence score (0-1)"
    )


# -----------------------------
# Queue / Job Responses
# -----------------------------

class ChatJobResponse(BaseModel):
    job_id: str = Field(..., description="Background job ID")
    status: str = Field(default="queued")


class ChatResultResponse(BaseModel):
    job_id: str = Field(..., description="Background job ID")
    result: Optional[StructuredAnswer] = Field(
        default=None,
        description="Structured answer from LLM"
    )
    status: str = Field(default="completed")
