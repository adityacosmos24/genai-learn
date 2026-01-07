from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Query, Path as ApiPath, HTTPException

from app.queue.connection import queue
from app.queue.worker import process_query
from app.rag.ingest import ingest_pdf, UPLOAD_DIR
from app.rag.schemas import (
    UploadPDFResponse,
    ChatJobResponse,
    ChatResultResponse,
)

from fastapi.middleware.cors import CORSMiddleware



app = FastAPI(title="PDF Chatter API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # OK for dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



# -----------------------------
# Health Check
# -----------------------------

@app.get("/")
def root():
    return {"status": "Server is up and running"}


# -----------------------------
# Upload PDF
# -----------------------------

@app.post("/upload-pdf", response_model=UploadPDFResponse)
def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    file_path = UPLOAD_DIR / file.filename

    with open(file_path, "wb") as f:
        f.write(file.file.read())

    document_id = ingest_pdf(file_path)

    return UploadPDFResponse(
        document_id=document_id,
        filename=file.filename,
        status="indexed"
    )


# -----------------------------
# Chat (Async)
# -----------------------------

@app.post("/chat", response_model=ChatJobResponse)
def chat(
    query: str = Query(..., description="User question"),
    document_id: str = Query(..., description="PDF document ID"),
    top_k: int = Query(5, ge=1, le=20)
):
    job = queue.enqueue(
        process_query,
        query,
        document_id,
        top_k
    )

    return ChatJobResponse(
        job_id=job.id,
        status="queued"
    )


# -----------------------------
# Fetch Result
# -----------------------------

@app.get("/result/{job_id}", response_model=ChatResultResponse)
def get_result(
    job_id: str = ApiPath(..., description="Background job ID")
):
    job = queue.fetch_job(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    if not job.is_finished:
        return ChatResultResponse(
            job_id=job_id,
            status="processing",
            result=None
        )

    return ChatResultResponse(
        job_id=job_id,
        status="completed",
        result=job.return_value
    )
