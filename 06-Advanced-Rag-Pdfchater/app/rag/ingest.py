import uuid
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore


# -----------------------------
# Configuration
# -----------------------------

UPLOAD_DIR = Path(__file__).parent.parent / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

QDRANT_URL = "http://vector-db:6333"
COLLECTION_NAME = "Pdf_Chatter"

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-large"
)


# -----------------------------
# Ingest PDF
# -----------------------------

def ingest_pdf(pdf_path: Path) -> str:
    """
    Ingests a PDF file into the vector database.

    Steps:
    - Load PDF
    - Chunk text
    - Embed chunks
    - Store in Qdrant

    Returns:
        document_id (str)
    """

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    document_id = str(uuid.uuid4())

    # Load PDF
    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()

    # Chunking
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=400
    )

    chunks = splitter.split_documents(documents)

    # Attach metadata
    for chunk in chunks:
        chunk.metadata.update({
            "document_id": document_id,
            "page_number": int(chunk.metadata.get("page", 0)) + 1,
            "source": pdf_path.name
        })

    # Store in Qdrant
    QdrantVectorStore.from_documents(
        documents=chunks,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
        embedding=embedding_model
    )

    return document_id
