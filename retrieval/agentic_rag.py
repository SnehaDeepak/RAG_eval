"""
retrieval/agentic_rag.py
Agentic RAG — a LangGraph agent that selects the best retrieval
strategy for each query dynamically, then generates a grounded answer.

The agent can:
  - Choose between naive, HyDE, CRAG, hybrid, or self-RAG
  - Reflect on the retrieved context quality
  - Re-retrieve with a different strategy if quality is low
  - Decide when the context is good enough to generate
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Annotated, Literal
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from config.azure_client import get_llm, get_vector_store
from retrieval.hyde_crag_hybrid import hyde_retrieve, crag_retrieve
from retrieval.self_rag import self_rag_retrieve_and_generate

RetrievalStrategy = Literal["naive", "hyde", "crag", "hybrid", "self_rag", "DONE"]


# ── State ──────────────────────────────────────────────────────────────────
@dataclass
class RAGState:
    messages: Annotated[list[BaseMessage], add_messages] = field(default_factory=list)
    question: str = ""
    retrieved_docs: list[str] = field(default_factory=list)
    context_quality: float = 0.0
    strategy_used: str = ""
    answer: str = ""
    attempts: int = 0


# ── Strategy selector schema ───────────────────────────────────────────────
class StrategyDecision(BaseModel):
    strategy: RetrievalStrategy = Field(
        description="Which retrieval strategy to use. "
                    "naive=simple vector search, "
                    "hyde=hypothetical doc embedding, "
                    "crag=corrective with web fallback, "
                    "hybrid=BM25+dense+reranking, "
                    "self_rag=reflective retrieve-and-generate, "
                    "DONE=generate answer with current context."
    )
    reasoning: str


STRATEGY_PROMPT = """You are a RAG strategy selector. Choose the best retrieval strategy.

Rules:
- Start with 'naive' for simple factual questions
- Use 'hyde' for complex questions where the question is very different from the answer style
- Use 'crag' when you're unsure if the knowledge base has relevant content
- Use 'hybrid' for questions with specific technical terms or product names
- Use 'self_rag' when answer faithfulness is critical (medical, legal, financial)
- Choose 'DONE' when context_quality > 0.7 or attempts >= 2

Current state:
Question: {question}
Attempts so far: {attempts}
Context quality (0-1): {quality}
Last strategy used: {last_strategy}
"""


# ── Nodes ──────────────────────────────────────────────────────────────────
def strategy_selector_node(state: RAGState) -> dict:
    """Selects which retrieval strategy to use next."""
    llm = get_llm(temperature=0.0)
    structured = llm.with_structured_output(StrategyDecision)

    decision: StrategyDecision = structured.invoke([
        SystemMessage(content=STRATEGY_PROMPT.format(
            question=state.question,
            attempts=state.attempts,
            quality=state.context_quality,
            last_strategy=state.strategy_used or "none",
        )),
        HumanMessage(content="Which strategy should we use?"),
    ])

    return {
        "strategy_used": decision.strategy,
        "attempts": state.attempts + 1,
        "messages": [HumanMessage(content=f"[Strategy] → {decision.strategy}: {decision.reasoning}")],
    }


def retrieval_node(state: RAGState) -> dict:
    """Executes the chosen retrieval strategy."""
    strategy = state.strategy_used
    question = state.question
    vs = get_vector_store()

    if strategy == "naive":
        docs = vs.similarity_search(question, k=4)
        retrieved = [d.page_content for d in docs]
        quality = 0.6   # baseline quality assumption

    elif strategy == "hyde":
        docs = hyde_retrieve(question, top_k=4)
        retrieved = [d["content"] for d in docs]
        quality = 0.72

    elif strategy == "crag":
        docs = crag_retrieve(question, top_k=4)
        retrieved = [d["content"] for d in docs]
        quality = max(d["relevance_score"] for d in docs) if docs else 0.3

    elif strategy == "hybrid":
        # For hybrid we need a corpus — in production load from your index
        # Here we fall back to dense search as the corpus source
        dense_docs = vs.similarity_search(question, k=8)
        corpus = [d.page_content for d in dense_docs]
        from retrieval.hyde_crag_hybrid import hybrid_retrieve
        docs = hybrid_retrieve(question, corpus=corpus, top_k=4)
        retrieved = [d["content"] for d in docs]
        quality = max(d.get("cross_encoder_score", 0.5) for d in docs) if docs else 0.4

    elif strategy == "self_rag":
        result = self_rag_retrieve_and_generate(question, top_k=4)
        return {
            "retrieved_docs": result["retrieved"],
            "answer": result["answer"],
            "context_quality": result["self_rag_score"],
            "messages": [HumanMessage(content=f"[Self-RAG] score={result['self_rag_score']:.2f}")],
        }

    else:
        retrieved = state.retrieved_docs
        quality = state.context_quality

    return {
        "retrieved_docs": retrieved,
        "context_quality": quality,
        "messages": [HumanMessage(content=f"[Retrieval] {len(retrieved)} docs, quality={quality:.2f}")],
    }


def generation_node(state: RAGState) -> dict:
    """Generates the final answer using the retrieved context."""
    llm = get_llm(temperature=0.2)
    context = "\n\n---\n\n".join(state.retrieved_docs)

    answer = llm.invoke([
        SystemMessage(content="Answer the question using ONLY the provided context. "
                               "Cite the relevant parts. If the context doesn't contain "
                               "enough information, say so explicitly."),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {state.question}"),
    ]).content

    return {
        "answer": answer,
        "messages": [HumanMessage(content=f"[Generator] Answer generated ({len(answer)} chars)")],
    }


def route_after_strategy(state: RAGState) -> str:
    """Conditional edge — route to retrieval or generation."""
    if state.strategy_used == "DONE" or state.attempts > 3:
        return "generate"
    if state.strategy_used == "self_rag":
        return "retrieve"   # self_rag handles generation internally
    return "retrieve"


def route_after_retrieval(state: RAGState) -> str:
    """After retrieval — either re-strategise or generate."""
    if state.answer:          # self_rag already generated
        return "end"
    if state.context_quality >= 0.7 or state.attempts >= 3:
        return "generate"
    return "strategy"         # try a different strategy


# ── Build graph ────────────────────────────────────────────────────────────
def build_agentic_rag_graph() -> StateGraph:
    builder = StateGraph(RAGState)

    builder.add_node("strategy", strategy_selector_node)
    builder.add_node("retrieve", retrieval_node)
    builder.add_node("generate", generation_node)

    builder.set_entry_point("strategy")

    builder.add_conditional_edges("strategy", route_after_strategy,
                                   {"retrieve": "retrieve", "generate": "generate"})
    builder.add_conditional_edges("retrieve", route_after_retrieval,
                                   {"strategy": "strategy", "generate": "generate", "end": END})
    builder.add_edge("generate", END)

    return builder.compile()


def agentic_rag(question: str) -> dict:
    """Run the agentic RAG pipeline on a question."""
    graph = build_agentic_rag_graph()
    initial = RAGState(
        question=question,
        messages=[HumanMessage(content=question)],
    )
    result = graph.invoke(initial, config={"configurable": {"thread_id": "rag-1"}})
    return {
        "answer": result.get("answer", ""),
        "strategy_used": result.get("strategy_used", ""),
        "context_quality": result.get("context_quality", 0.0),
        "attempts": result.get("attempts", 0),
    }
