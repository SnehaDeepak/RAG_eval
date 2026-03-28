"""
observability/langsmith_tracer.py
LangSmith tracing — logs every LLM call, retrieval step, and evaluation score.

LangSmith is the production observability standard for LangChain/LangGraph apps.
"""

import os
from langsmith import Client
from langsmith.run_helpers import traceable


# Initialise LangSmith client
_client: Client | None = None


def get_langsmith_client() -> Client | None:
    global _client
    if _client is None and os.getenv("LANGCHAIN_API_KEY"):
        _client = Client()
    return _client


@traceable(name="rag_pipeline", run_type="chain")
def traced_rag_pipeline(question: str, strategy: str, answer: str,
                         scores: dict, latency: float) -> dict:
    """
    Wrap a RAG pipeline run in a LangSmith trace.
    Automatically logs inputs, outputs, and metadata.

    LangSmith will show this as a top-level run with child spans
    for each retrieval and generation step.
    """
    return {
        "question": question,
        "strategy": strategy,
        "answer": answer,
        "evaluation_scores": scores,
        "latency_seconds": latency,
    }


def log_evaluation_to_langsmith(run_id: str, scores: dict) -> None:
    """Log LLM-as-Judge scores as feedback on a LangSmith run."""
    client = get_langsmith_client()
    if client is None:
        return

    score_map = {
        "faithfulness": scores.get("faithfulness", 0),
        "answer_relevance": scores.get("answer_relevance", 0),
        "context_precision": scores.get("context_precision", 0),
        "context_recall": scores.get("context_recall", 0),
        "overall_score": scores.get("overall_score", 0),
    }

    for key, value in score_map.items():
        client.create_feedback(
            run_id=run_id,
            key=key,
            score=value,
            comment=scores.get("reasoning", ""),
        )


"""
observability/langfuse_tracer.py
Langfuse tracing — alternative to LangSmith, open-source, self-hostable.
Preferred when you need on-premise observability (e.g. Citi, Wells Fargo).
"""

import os
from functools import lru_cache


@lru_cache(maxsize=1)
def get_langfuse():
    """Returns a Langfuse client if credentials are configured."""
    try:
        from langfuse import Langfuse
        if os.getenv("LANGFUSE_PUBLIC_KEY"):
            return Langfuse(
                public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
                secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
                host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
            )
    except ImportError:
        pass
    return None


def trace_rag_run(
    question: str,
    strategy: str,
    answer: str,
    context: str,
    scores: dict,
    latency: float,
    session_id: str | None = None,
) -> str | None:
    """
    Log a complete RAG pipeline run to Langfuse.

    Returns the trace ID for later score updates, or None if Langfuse
    is not configured.
    """
    lf = get_langfuse()
    if lf is None:
        return None

    trace = lf.trace(
        name="rag_pipeline",
        input={"question": question, "strategy": strategy},
        output={"answer": answer},
        metadata={
            "latency_seconds": latency,
            "context_length": len(context),
            **scores,
        },
        session_id=session_id,
        tags=[strategy, "rag"],
    )

    # Log individual evaluation scores as Langfuse "scores"
    for metric, value in scores.items():
        if isinstance(value, (int, float)):
            lf.score(
                trace_id=trace.id,
                name=metric,
                value=value,
                comment=scores.get("reasoning", ""),
            )

    lf.flush()
    return trace.id
