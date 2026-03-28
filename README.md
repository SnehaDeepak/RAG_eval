# Advanced RAG Evaluation Pipeline
### HyDE · CRAG · Self-RAG · LLM-as-Judge · LangSmith · Langfuse on Azure

[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.3.x-green)](https://langchain.com)
[![Azure OpenAI](https://img.shields.io/badge/Azure%20OpenAI-GPT--4o-orange)](https://azure.microsoft.com)
[![RAGAs](https://img.shields.io/badge/RAGAs-0.1.x-purple)](https://docs.ragas.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## What this is

A production-grade RAG pipeline implementing advanced retrieval techniques — HyDE, CRAG, Self-RAG, hybrid BM25+dense search with cross-encoder re-ranking — with a full **LLM-as-Judge evaluation framework** that scores response quality automatically.

Built on **Azure OpenAI (GPT-4o)** and **Azure AI Search**, with **LangSmith** and **Langfuse** for observability.

This repo directly demonstrates the #1 skill gap companies like AT&T, Citi, and Wells Fargo test for in senior AI coding rounds.

---

## Retrieval techniques implemented

| Technique | File | What it does |
|---|---|---|
| Naive RAG | `retrieval/naive_rag.py` | Baseline — dense vector search only |
| HyDE | `retrieval/hyde.py` | Generates a hypothetical answer, embeds it, retrieves on that |
| CRAG | `retrieval/crag.py` | Corrective RAG — scores retrieved docs, web-searches if quality is low |
| Self-RAG | `retrieval/self_rag.py` | LLM decides whether to retrieve at all; evaluates its own answer |
| Hybrid Search | `retrieval/hybrid.py` | BM25 + dense retrieval combined, cross-encoder re-ranking |
| Agentic RAG | `retrieval/agentic_rag.py` | LangGraph agent decides retrieval strategy dynamically |

---

## Evaluation framework

The evaluation module implements **LLM-as-Judge** — using GPT-4o to score RAG outputs across 4 dimensions:

```
                    ┌─────────────────────────────┐
  Question ──────── │                             │
  Context  ──────── │    LLM-as-Judge (GPT-4o)   │ ──► Score 0.0–1.0
  Answer   ──────── │                             │ ──► Reasoning
                    └─────────────────────────────┘

  Metrics:
  ├── Faithfulness      — is the answer grounded in the context?
  ├── Answer Relevance  — does it actually answer the question?
  ├── Context Precision — are retrieved chunks actually useful?
  └── Context Recall    — did we retrieve everything needed?
```

Scores are logged to both **LangSmith** and **Langfuse** for dashboarding.

---

## Repo structure

```
advanced-rag-evaluation-pipeline/
├── ingestion/
│   ├── loader.py           # PDF, DOCX, URL loaders
│   ├── chunker.py          # Semantic, hierarchical, sliding-window chunking
│   └── embedder.py         # Azure OpenAI text-embedding-3-large
├── retrieval/
│   ├── naive_rag.py        # Baseline dense vector retrieval
│   ├── hyde.py             # HyDE — hypothetical document embeddings
│   ├── crag.py             # Corrective RAG
│   ├── self_rag.py         # Self-RAG with reflection
│   ├── hybrid.py           # BM25 + dense + cross-encoder re-ranking
│   └── agentic_rag.py      # LangGraph-based adaptive retrieval
├── generation/
│   ├── generator.py        # Answer generation with citation
│   └── prompts.py          # All prompt templates
├── evaluation/
│   ├── llm_judge.py        # LLM-as-Judge scorer (GPT-4o structured output)
│   ├── ragas_eval.py       # RAGAs framework integration
│   ├── metrics.py          # Metric definitions and aggregation
│   └── benchmark.py        # Compare all retrieval strategies head-to-head
├── observability/
│   ├── langsmith_tracer.py # LangSmith run logging
│   └── langfuse_tracer.py  # Langfuse trace + score logging
├── config/
│   ├── settings.py         # Pydantic settings
│   └── azure_client.py     # Azure OpenAI + AI Search clients
├── tests/
│   ├── test_llm_judge.py
│   ├── test_hyde.py
│   ├── test_crag.py
│   └── test_hybrid.py
├── notebooks/
│   ├── 01_ingestion.ipynb
│   ├── 02_retrieval_comparison.ipynb
│   └── 03_evaluation_dashboard.ipynb
├── app.py                  # FastAPI endpoint
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick start

```bash
git clone https://github.com/SnehaDeepak/RAG_eval.git
cd RAG_eval
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in Azure keys

# Ingest some documents
python -m ingestion.loader --source ./docs --index my-rag-index

# Run evaluation benchmark across all retrieval strategies
python -m evaluation.benchmark --query "What is the refund policy?" --top_k 4

# Start the API
python app.py
```

---

## Key concepts demonstrated

### HyDE (Hypothetical Document Embeddings)
```python
# Instead of embedding the raw question, generate a hypothetical answer
# and embed that — much closer to what a real answer looks like.
hypothetical_answer = llm.invoke(f"Write a short answer to: {question}")
results = vector_store.similarity_search(hypothetical_answer, k=top_k)
```

### CRAG (Corrective RAG)
```python
# Score each retrieved document for relevance
# If below threshold — fall back to web search
scores = relevance_scorer(question, retrieved_docs)
if max(scores) < RELEVANCE_THRESHOLD:
    docs = web_search_fallback(question)
```

### LLM-as-Judge
```python
# GPT-4o scores your RAG output — no human needed for evaluation
score = llm_judge.evaluate(
    question=question,
    context=retrieved_context,
    answer=generated_answer
)
# Returns: faithfulness=0.92, relevance=0.87, precision=0.78, recall=0.85
```

