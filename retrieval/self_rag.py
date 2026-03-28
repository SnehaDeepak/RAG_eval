"""
retrieval/self_rag.py
Self-RAG — the model reflects on whether it needs retrieval at all,
then evaluates its own generated answer before returning it.

Three reflection steps:
  1. Retrieve? — does this question need external documents?
  2. Relevant? — are the retrieved docs actually useful?
  3. Supported? — is the generated answer grounded in the context?
"""

from __future__ import annotations
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from config.azure_client import get_llm, get_vector_store


# ── Reflection schemas ────────────────────────────────────────────────────
class RetrievalDecision(BaseModel):
    needs_retrieval: bool
    reason: str


class RelevanceDecision(BaseModel):
    is_relevant: bool
    reason: str


class SupportDecision(BaseModel):
    is_supported: bool
    confidence: float = Field(ge=0.0, le=1.0)
    issues: list[str] = Field(default_factory=list)


def self_rag_retrieve_and_generate(
    question: str,
    top_k: int = 4,
) -> dict:
    """
    Self-RAG pipeline — reflect before, during, and after retrieval.

    Returns a dict with:
      - answer: final generated answer
      - retrieved: list of docs used (empty if retrieval skipped)
      - reflections: dict of all reflection decisions made
      - self_rag_score: confidence score from final reflection
    """
    llm = get_llm(temperature=0.0)
    gen_llm = get_llm(temperature=0.3)
    vs = get_vector_store()
    reflections = {}

    # ── Step 1: Decide if retrieval is needed ─────────────────────────────
    retrieval_decision: RetrievalDecision = llm.with_structured_output(
        RetrievalDecision
    ).invoke([
        SystemMessage(content="Decide if external document retrieval is needed to answer this question accurately."),
        HumanMessage(content=f"Question: {question}\n\nDoes this require retrieving external documents?"),
    ])
    reflections["needs_retrieval"] = retrieval_decision.needs_retrieval

    retrieved_docs = []

    if retrieval_decision.needs_retrieval:
        # ── Step 2: Retrieve ──────────────────────────────────────────────
        raw_docs = vs.similarity_search(question, k=top_k)

        # ── Step 3: Assess relevance of each doc ─────────────────────────
        relevant_docs = []
        for doc in raw_docs:
            rel_decision: RelevanceDecision = llm.with_structured_output(
                RelevanceDecision
            ).invoke([
                SystemMessage(content="Assess if this document chunk is relevant to the question."),
                HumanMessage(
                    content=f"Question: {question}\n\nDocument: {doc.page_content[:400]}\n\nIs this relevant?"
                ),
            ])
            if rel_decision.is_relevant:
                relevant_docs.append(doc)

        retrieved_docs = relevant_docs or raw_docs[:2]   # fallback to top 2 if nothing passes
        reflections["relevant_docs_count"] = len(relevant_docs)

    # ── Step 4: Generate answer ────────────────────────────────────────────
    context = "\n\n".join(d.page_content for d in retrieved_docs) if retrieved_docs else ""
    prompt = (
        f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        if context
        else f"Question: {question}\n\nAnswer:"
    )
    answer = gen_llm.invoke([HumanMessage(content=prompt)]).content

    # ── Step 5: Self-evaluate the answer ──────────────────────────────────
    support_decision: SupportDecision = llm.with_structured_output(
        SupportDecision
    ).invoke([
        SystemMessage(
            content="Evaluate if the generated answer is fully supported by the provided context. "
                    "Identify any claims not traceable to the context."
        ),
        HumanMessage(
            content=f"Context: {context[:1000]}\n\nAnswer: {answer}\n\nIs every claim in the answer supported?"
        ),
    ])
    reflections["answer_supported"] = support_decision.is_supported
    reflections["support_confidence"] = support_decision.confidence
    reflections["issues"] = support_decision.issues

    return {
        "answer": answer,
        "retrieved": [d.page_content for d in retrieved_docs],
        "reflections": reflections,
        "self_rag_score": support_decision.confidence,
    }
