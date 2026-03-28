"""
evaluation/benchmark.py
Head-to-head benchmark of all retrieval strategies using LLM-as-Judge.

Run:
    python -m evaluation.benchmark --queries_file eval_queries.json
    python -m evaluation.benchmark --query "What is the refund policy?" --top_k 4

Output: a ranked table of strategies by overall_score, faithfulness, and relevance.
"""

from __future__ import annotations
import json
import argparse
import time
from dataclasses import dataclass, field, asdict
from config.azure_client import get_llm, get_vector_store
from retrieval.hyde_crag_hybrid import hyde_retrieve, crag_retrieve
from retrieval.self_rag import self_rag_retrieve_and_generate
from evaluation.llm_judge import LLMJudge

STRATEGIES = ["naive", "hyde", "crag", "self_rag"]


@dataclass
class StrategyResult:
    strategy: str
    question: str
    answer: str
    context: str
    latency_sec: float
    faithfulness: float = 0.0
    answer_relevance: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    overall_score: float = 0.0
    reasoning: str = ""
    error: str = ""


def run_strategy(strategy: str, question: str, top_k: int = 4) -> tuple[str, str, float]:
    """
    Run a single retrieval strategy and return (answer, context, latency).
    """
    vs = get_vector_store()
    llm = get_llm(temperature=0.2)
    start = time.time()

    try:
        if strategy == "naive":
            docs = vs.similarity_search(question, k=top_k)
            context = "\n\n".join(d.page_content for d in docs)
            from langchain_core.messages import HumanMessage, SystemMessage
            answer = llm.invoke([
                SystemMessage(content="Answer using only the provided context."),
                HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}"),
            ]).content

        elif strategy == "hyde":
            docs = hyde_retrieve(question, top_k=top_k)
            context = "\n\n".join(d["content"] for d in docs)
            from langchain_core.messages import HumanMessage, SystemMessage
            answer = llm.invoke([
                SystemMessage(content="Answer using only the provided context."),
                HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}"),
            ]).content

        elif strategy == "crag":
            docs = crag_retrieve(question, top_k=top_k)
            context = "\n\n".join(d["content"] for d in docs)
            from langchain_core.messages import HumanMessage, SystemMessage
            answer = llm.invoke([
                SystemMessage(content="Answer using only the provided context."),
                HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}"),
            ]).content

        elif strategy == "self_rag":
            result = self_rag_retrieve_and_generate(question, top_k=top_k)
            answer = result["answer"]
            context = "\n\n".join(result["retrieved"])

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        latency = round(time.time() - start, 2)
        return answer, context, latency

    except Exception as e:
        return f"ERROR: {e}", "", round(time.time() - start, 2)


def benchmark(
    questions: list[str],
    top_k: int = 4,
    strategies: list[str] | None = None,
) -> list[StrategyResult]:
    """
    Run all strategies on all questions and evaluate with LLM-as-Judge.

    Returns a flat list of StrategyResult objects.
    """
    strategies = strategies or STRATEGIES
    judge = LLMJudge()
    results = []

    for question in questions:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print(f"{'='*60}")

        for strategy in strategies:
            print(f"  Running {strategy}...", end=" ", flush=True)
            answer, context, latency = run_strategy(strategy, question, top_k)

            result = StrategyResult(
                strategy=strategy,
                question=question,
                answer=answer,
                context=context,
                latency_sec=latency,
            )

            if not answer.startswith("ERROR"):
                try:
                    score = judge.evaluate(
                        question=question,
                        context=context,
                        answer=answer,
                    )
                    result.faithfulness = score.faithfulness
                    result.answer_relevance = score.answer_relevance
                    result.context_precision = score.context_precision
                    result.context_recall = score.context_recall
                    result.overall_score = score.overall_score
                    result.reasoning = score.reasoning
                except Exception as e:
                    result.error = str(e)
            else:
                result.error = answer

            print(f"score={result.overall_score:.2f}, latency={latency}s")
            results.append(result)

    return results


def print_summary(results: list[StrategyResult]) -> None:
    """Print a ranked summary table."""
    # Average by strategy
    from collections import defaultdict
    by_strategy: dict[str, list[StrategyResult]] = defaultdict(list)
    for r in results:
        by_strategy[r.strategy].append(r)

    print(f"\n{'='*70}")
    print(f"{'STRATEGY BENCHMARK SUMMARY':^70}")
    print(f"{'='*70}")
    print(f"{'Strategy':<12} {'Overall':>8} {'Faithful':>9} {'Relevance':>10} {'Latency':>9}")
    print(f"{'-'*12} {'-'*8} {'-'*9} {'-'*10} {'-'*9}")

    ranked = []
    for strategy, rs in by_strategy.items():
        valid = [r for r in rs if not r.error]
        if valid:
            avg_overall = sum(r.overall_score for r in valid) / len(valid)
            avg_faith = sum(r.faithfulness for r in valid) / len(valid)
            avg_rel = sum(r.answer_relevance for r in valid) / len(valid)
            avg_lat = sum(r.latency_sec for r in valid) / len(valid)
            ranked.append((strategy, avg_overall, avg_faith, avg_rel, avg_lat))

    for row in sorted(ranked, key=lambda x: x[1], reverse=True):
        print(f"{row[0]:<12} {row[1]:>8.3f} {row[2]:>9.3f} {row[3]:>10.3f} {row[4]:>8.1f}s")

    print(f"{'='*70}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, help="Single query to benchmark")
    parser.add_argument("--queries_file", type=str, help="JSON file with list of queries")
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--output", type=str, help="Save results to JSON file")
    args = parser.parse_args()

    if args.queries_file:
        with open(args.queries_file) as f:
            questions = json.load(f)
    elif args.query:
        questions = [args.query]
    else:
        questions = [
            "What is the company refund policy?",
            "How do I reset my password?",
            "What are the system requirements?",
        ]

    results = benchmark(questions, top_k=args.top_k)
    print_summary(results)

    if args.output:
        with open(args.output, "w") as f:
            json.dump([asdict(r) for r in results], f, indent=2)
        print(f"\nResults saved to {args.output}")
