# flake8: noqa

import json
from typing import Dict, Any

from openai import OpenAI
from pydantic import ValidationError

from app.rag.retriever import retrieve_chunks, build_context
from app.rag.prompt import build_system_prompt
from app.rag.schemas import StructuredAnswer


client = OpenAI()


# -----------------------------
# Worker Entry Point
# -----------------------------

def process_query(
    query: str,
    document_id: str,
    top_k: int = 5
) -> Dict[str, Any]:
    """
    Background worker function for answering queries from a PDF.
    """

    # 1. Retrieve relevant chunks
    chunks = retrieve_chunks(
        query=query,
        document_id=document_id,
        top_k=top_k
    )

    if not chunks:
        return {
            "answer": "The answer is not available in the provided document.",
            "key_points": [],
            "references": [],
            "confidence": 0.0
        }

    # 2. Build context
    context = build_context(chunks)

    # 3. Build strict system prompt
    system_prompt = build_system_prompt(context)

    # 4. Call LLM
    completion = client.chat.completions.create(
        model="gpt-4.1",
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ]
    )

    raw_output = completion.choices[0].message.content.strip()

    # 5. Parse JSON
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"LLM did not return valid JSON.\nOutput:\n{raw_output}"
        ) from e

    # 6. Validate schema
    try:
        structured_answer = StructuredAnswer(**parsed)
    except ValidationError as e:
        raise ValueError(
            f"LLM output does not match schema.\nErrors:\n{e}"
        ) from e

    # 7. Return serializable dict
    return structured_answer.model_dump()
    