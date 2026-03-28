"""
retrieval/hyde.py
HyDE — Hypothetical Document Embeddings.

The insight: embedding a hypothetical answer is closer in embedding space
to real answer chunks than embedding the raw question.
"""

from langchain_core.messages import HumanMessage
from langchain_openai import AzureOpenAIEmbeddings
from config.azure_client import get_llm, get_vector_store

HYDE_PROMPT = """Write a short, factual paragraph that would directly answer
the following question. Write as if you are an expert.
Do not say 'I' or 'the answer is'. Just write the content.

Question: {question}

Hypothetical answer:"""


def hyde_retrieve(question: str, top_k: int = 4) -> list[dict]:
    """
    HyDE retrieval — generate hypothetical answer, embed it, retrieve on that.

    1. Ask GPT-4o to write a hypothetical answer to the question
    2. Embed the hypothetical answer (not the question)
    3. Use that embedding as the search vector

    Why this works: the hypothetical answer is much closer in embedding space
    to real answer chunks than the raw question string.
    """
    llm = get_llm(temperature=0.3)
    vs = get_vector_store()

    # Step 1: Generate hypothetical answer
    hypothetical_doc = llm.invoke(
        [HumanMessage(content=HYDE_PROMPT.format(question=question))]
    ).content

    # Step 2 & 3: Embed hypothetical answer and retrieve
    docs = vs.similarity_search(hypothetical_doc, k=top_k)

    return [
        {
            "content": d.page_content,
            "source": d.metadata.get("source", "unknown"),
            "retrieval_method": "hyde",
            "hypothetical_doc": hypothetical_doc[:200],
        }
        for d in docs
    ]


"""
retrieval/crag.py
CRAG — Corrective RAG.

Evaluates retrieved documents for relevance before using them.
Falls back to web search if retrieved docs are below the quality threshold.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from config.azure_client import get_llm, get_vector_store
from tools.search_tool import bing_search

RELEVANCE_THRESHOLD = 0.6

RELEVANCE_JUDGE_PROMPT = """Rate how relevant this document chunk is for answering the question.

Question: {question}
Document chunk: {chunk}

Return a score from 0.0 (completely irrelevant) to 1.0 (perfectly relevant).
"""


class RelevanceScore(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    reason: str


def crag_retrieve(question: str, top_k: int = 4) -> list[dict]:
    """
    CRAG retrieval — retrieve, score relevance, correct if needed.

    1. Retrieve top_k docs from vector store
    2. Score each doc for relevance using GPT-4o
    3. If best score < threshold, fall back to Bing web search
    4. Return the best docs (vector or web, whichever scored higher)
    """
    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(RelevanceScore)
    vs = get_vector_store()

    # Step 1: Initial retrieval
    docs = vs.similarity_search(question, k=top_k)

    # Step 2: Score each doc
    scored_docs = []
    for doc in docs:
        score_obj: RelevanceScore = structured_llm.invoke([
            SystemMessage(content="You are a relevance scoring expert."),
            HumanMessage(content=RELEVANCE_JUDGE_PROMPT.format(
                question=question,
                chunk=doc.page_content[:500],
            )),
        ])
        scored_docs.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "relevance_score": score_obj.score,
            "retrieval_method": "crag_vector",
        })

    max_score = max(d["relevance_score"] for d in scored_docs) if scored_docs else 0.0

    # Step 3: Fallback to web search if quality is too low
    if max_score < RELEVANCE_THRESHOLD:
        web_results = bing_search.invoke({"query": question, "num_results": top_k})
        for r in web_results:
            scored_docs.append({
                "content": r.get("snippet", ""),
                "source": r.get("url", "web"),
                "relevance_score": 0.7,   # web results get a default score
                "retrieval_method": "crag_web_fallback",
            })

    # Step 4: Return sorted by relevance score
    return sorted(scored_docs, key=lambda x: x["relevance_score"], reverse=True)[:top_k]


"""
retrieval/hybrid.py
Hybrid search — BM25 (keyword) + dense vector retrieval + cross-encoder re-ranking.

Combines the strengths of:
- BM25: exact keyword matching, handles rare terms well
- Dense: semantic similarity, handles paraphrase well
- Cross-encoder: expensive but highly accurate re-ranking of the combined set
"""

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from config.azure_client import get_vector_store

# Cross-encoder for re-ranking — runs on CPU, no API cost
_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_cross_encoder: CrossEncoder | None = None


def _get_cross_encoder() -> CrossEncoder:
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(_CROSS_ENCODER_MODEL)
    return _cross_encoder


def hybrid_retrieve(
    question: str,
    corpus: list[str],
    top_k: int = 4,
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> list[dict]:
    """
    Hybrid retrieval with cross-encoder re-ranking.

    1. Run BM25 keyword search on corpus
    2. Run dense vector search via Azure AI Search
    3. Combine scores using Reciprocal Rank Fusion (RRF)
    4. Re-rank top candidates with a cross-encoder
    5. Return top_k results

    Args:
        question: User query.
        corpus: List of document strings for BM25 (pre-loaded).
        top_k: Number of results to return.
        dense_weight: Weight for dense retrieval scores in fusion.
        bm25_weight: Weight for BM25 scores in fusion.
    """
    vs = get_vector_store()
    cross_encoder = _get_cross_encoder()

    # ── BM25 retrieval ────────────────────────────────────────────────────
    tokenized_corpus = [doc.lower().split() for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(question.lower().split())
    bm25_ranked = sorted(
        enumerate(bm25_scores), key=lambda x: x[1], reverse=True
    )[:top_k * 2]

    # ── Dense retrieval ────────────────────────────────────────────────────
    dense_docs = vs.similarity_search_with_score(question, k=top_k * 2)

    # ── Reciprocal Rank Fusion ─────────────────────────────────────────────
    rrf_scores: dict[str, float] = {}
    k_rrf = 60   # RRF constant

    for rank, (idx, _) in enumerate(bm25_ranked):
        doc_key = corpus[idx][:50]
        rrf_scores[doc_key] = rrf_scores.get(doc_key, 0) + bm25_weight / (k_rrf + rank)

    for rank, (doc, score) in enumerate(dense_docs):
        doc_key = doc.page_content[:50]
        rrf_scores[doc_key] = rrf_scores.get(doc_key, 0) + dense_weight / (k_rrf + rank)

    # ── Collect top candidates for re-ranking ─────────────────────────────
    all_candidates = []
    seen = set()
    for doc, _ in dense_docs:
        key = doc.page_content[:50]
        if key not in seen:
            all_candidates.append(doc.page_content)
            seen.add(key)

    for idx, _ in bm25_ranked:
        key = corpus[idx][:50]
        if key not in seen:
            all_candidates.append(corpus[idx])
            seen.add(key)

    candidates = all_candidates[:top_k * 3]

    # ── Cross-encoder re-ranking ──────────────────────────────────────────
    if candidates:
        pairs = [(question, doc) for doc in candidates]
        ce_scores = cross_encoder.predict(pairs)
        reranked = sorted(
            zip(candidates, ce_scores), key=lambda x: x[1], reverse=True
        )
        return [
            {
                "content": doc,
                "cross_encoder_score": round(float(score), 4),
                "retrieval_method": "hybrid_reranked",
            }
            for doc, score in reranked[:top_k]
        ]

    return []
