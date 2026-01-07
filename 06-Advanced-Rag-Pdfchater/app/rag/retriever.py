from typing import List

from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document


# -----------------------------
# Configuration
# -----------------------------

QDRANT_URL = "http://vector-db:6333"
COLLECTION_NAME = "learning_vectors"

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-large"
)

vector_store = QdrantVectorStore.from_existing_collection(
    url=QDRANT_URL,
    collection_name=COLLECTION_NAME,
    embedding=embedding_model
)


# -----------------------------
# Retrieval Logic
# -----------------------------

def retrieve_chunks(
    query: str,
    document_id: str,
    top_k: int = 5
) -> List[Document]:
    """
    Retrieve top-k relevant chunks for a query from a specific document.
    """

    results = vector_store.similarity_search(
        query=query,
        k=top_k,
        filter={
            "document_id": document_id
        }
    )

    return results


def build_context(chunks: List[Document]) -> str:
    """
    Builds a clean, deterministic context string for the LLM.
    """

    context_blocks = []

    for chunk in chunks:
        meta = chunk.metadata

        block = (
            f"Page Content:\n{chunk.page_content}\n\n"
            f"Page Number: {meta.get('page_number')}\n"
            f"Source: {meta.get('source')}\n"
            f"Document ID: {meta.get('document_id')}"
        )

        context_blocks.append(block)

    return "\n\n---\n\n".join(context_blocks)
