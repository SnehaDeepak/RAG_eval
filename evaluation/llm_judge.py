"""
evaluation/llm_judge.py

LLM-as-Judge implementation using GPT-4o with structured output.

This is the single most commonly tested skill in senior RAG coding rounds (2026).
The judge scores RAG outputs across 4 dimensions without needing ground-truth labels.

Usage:
    judge = LLMJudge()
    result = judge.evaluate(
        question="What is the refund policy?",
        context="Our refund policy allows returns within 30 days...",
        answer="You can return items within 30 days of purchase.",
    )
    print(result.faithfulness)   # 0.95
    print(result.reasoning)      # "The answer is fully supported by..."
"""

from __future__ import annotations
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from config.azure_client import get_llm


# ── Output schema — GPT-4o returns this validated structure ───────────────
class JudgeScore(BaseModel):
    """Structured evaluation output from the LLM judge."""

    faithfulness: float = Field(
        ge=0.0, le=1.0,
        description="Is every claim in the answer supported by the context? "
                    "1.0 = fully grounded, 0.0 = hallucinated."
    )
    answer_relevance: float = Field(
        ge=0.0, le=1.0,
        description="Does the answer directly address the question asked? "
                    "1.0 = perfectly relevant, 0.0 = completely off-topic."
    )
    context_precision: float = Field(
        ge=0.0, le=1.0,
        description="What fraction of the retrieved context is actually useful "
                    "for answering this question? 1.0 = all relevant, 0.0 = all noise."
    )
    context_recall: float = Field(
        ge=0.0, le=1.0,
        description="Does the context contain all information needed to answer "
                    "the question fully? 1.0 = complete, 0.0 = missing everything."
    )
    overall_score: float = Field(
        ge=0.0, le=1.0,
        description="Weighted aggregate score: faithfulness×0.35 + relevance×0.35 "
                    "+ precision×0.15 + recall×0.15"
    )
    reasoning: str = Field(
        description="2-3 sentence explanation of the scores, highlighting the "
                    "main strengths and weaknesses."
    )
    issues: list[str] = Field(
        default_factory=list,
        description="Specific problems found (hallucinations, missing info, etc.)"
    )


JUDGE_SYSTEM_PROMPT = """You are an expert RAG evaluation judge.
Your job is to objectively score the quality of a RAG system's output.

Be strict and precise:
- Faithfulness: only give high scores if EVERY claim is traceable to the context.
  If the answer says something not in the context, faithfulness must be low.
- Answer Relevance: the answer must directly address what was asked.
  A technically correct but off-topic answer scores low.
- Context Precision: penalise noisy, irrelevant retrieved chunks.
- Context Recall: penalise when the context is missing key information.

The overall_score must equal: faithfulness×0.35 + answer_relevance×0.35 + context_precision×0.15 + context_recall×0.15.
Round to 2 decimal places.
"""

JUDGE_USER_TEMPLATE = """Evaluate this RAG output:

QUESTION:
{question}

RETRIEVED CONTEXT:
{context}

GENERATED ANSWER:
{answer}

Score each dimension from 0.0 to 1.0 and explain your reasoning.
"""


class LLMJudge:
    """
    LLM-as-Judge evaluator using GPT-4o with structured output.
    No ground-truth labels needed — the LLM evaluates quality directly.
    """

    def __init__(self, temperature: float = 0.0):
        self._llm = get_llm(temperature=temperature)
        self._structured_llm = self._llm.with_structured_output(JudgeScore)

    def evaluate(
        self,
        question: str,
        context: str,
        answer: str,
    ) -> JudgeScore:
        """
        Evaluate a single RAG output.

        Args:
            question: The original user question.
            context: The retrieved context passed to the generator.
            answer: The generated answer to evaluate.

        Returns:
            JudgeScore with 4 metric scores, overall score, reasoning, and issues.
        """
        messages = [
            SystemMessage(content=JUDGE_SYSTEM_PROMPT),
            HumanMessage(
                content=JUDGE_USER_TEMPLATE.format(
                    question=question,
                    context=context[:3000],   # truncate to avoid token limits
                    answer=answer,
                )
            ),
        ]

        score: JudgeScore = self._structured_llm.invoke(messages)
        return score

    def evaluate_batch(
        self,
        samples: list[dict],
    ) -> list[JudgeScore]:
        """
        Evaluate a batch of RAG outputs.

        Args:
            samples: List of dicts with keys: question, context, answer.

        Returns:
            List of JudgeScore objects, one per sample.
        """
        return [
            self.evaluate(
                question=s["question"],
                context=s["context"],
                answer=s["answer"],
            )
            for s in samples
        ]

    def average_scores(self, scores: list[JudgeScore]) -> dict:
        """Compute average metrics across a batch of evaluations."""
        if not scores:
            return {}
        n = len(scores)
        return {
            "faithfulness":      round(sum(s.faithfulness for s in scores) / n, 3),
            "answer_relevance":  round(sum(s.answer_relevance for s in scores) / n, 3),
            "context_precision": round(sum(s.context_precision for s in scores) / n, 3),
            "context_recall":    round(sum(s.context_recall for s in scores) / n, 3),
            "overall_score":     round(sum(s.overall_score for s in scores) / n, 3),
            "num_samples":       n,
        }
