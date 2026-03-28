"""
tests/test_llm_judge.py
Unit and integration tests for the LLM-as-Judge evaluator.
Tests the structured output, score validation, and batch evaluation.
"""

import pytest
from unittest.mock import patch, MagicMock
from evaluation.llm_judge import LLMJudge, JudgeScore


def make_mock_judge_score(**kwargs) -> JudgeScore:
    defaults = {
        "faithfulness": 0.9,
        "answer_relevance": 0.85,
        "context_precision": 0.75,
        "context_recall": 0.8,
        "overall_score": 0.87,
        "reasoning": "The answer is well-grounded and relevant.",
        "issues": [],
    }
    defaults.update(kwargs)
    return JudgeScore(**defaults)


class TestJudgeScore:
    """Test the Pydantic schema validation."""

    def test_score_validates_range(self):
        with pytest.raises(Exception):
            JudgeScore(faithfulness=1.5, answer_relevance=0.8,
                       context_precision=0.7, context_recall=0.6,
                       overall_score=0.8, reasoning="test")

    def test_score_valid(self):
        score = make_mock_judge_score()
        assert 0.0 <= score.faithfulness <= 1.0
        assert 0.0 <= score.overall_score <= 1.0

    def test_issues_defaults_to_empty_list(self):
        score = make_mock_judge_score()
        assert score.issues == []


class TestLLMJudge:
    """Test judge evaluation with mocked LLM."""

    @patch("evaluation.llm_judge.get_llm")
    def test_evaluate_returns_judge_score(self, mock_get_llm):
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_llm.with_structured_output.return_value = mock_structured
        mock_structured.invoke.return_value = make_mock_judge_score()

        judge = LLMJudge()
        result = judge.evaluate(
            question="What is the refund policy?",
            context="Customers can return items within 30 days of purchase.",
            answer="You can return items within 30 days.",
        )

        assert isinstance(result, JudgeScore)
        assert result.faithfulness == 0.9
        mock_structured.invoke.assert_called_once()

    @patch("evaluation.llm_judge.get_llm")
    def test_evaluate_batch(self, mock_get_llm):
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_llm.with_structured_output.return_value = mock_structured
        mock_structured.invoke.return_value = make_mock_judge_score()

        judge = LLMJudge()
        samples = [
            {"question": "Q1?", "context": "Context 1", "answer": "Answer 1"},
            {"question": "Q2?", "context": "Context 2", "answer": "Answer 2"},
        ]
        results = judge.evaluate_batch(samples)

        assert len(results) == 2
        assert mock_structured.invoke.call_count == 2

    @patch("evaluation.llm_judge.get_llm")
    def test_average_scores(self, mock_get_llm):
        mock_get_llm.return_value = MagicMock()
        judge = LLMJudge()

        scores = [
            make_mock_judge_score(overall_score=0.8, faithfulness=0.9),
            make_mock_judge_score(overall_score=0.6, faithfulness=0.7),
        ]
        avg = judge.average_scores(scores)

        assert avg["overall_score"] == 0.7
        assert avg["faithfulness"] == 0.8
        assert avg["num_samples"] == 2

    @patch("evaluation.llm_judge.get_llm")
    def test_average_scores_empty(self, mock_get_llm):
        mock_get_llm.return_value = MagicMock()
        judge = LLMJudge()
        assert judge.average_scores([]) == {}

    @patch("evaluation.llm_judge.get_llm")
    def test_low_faithfulness_for_hallucination(self, mock_get_llm):
        """
        Regression test: if the answer contains claims not in context,
        faithfulness should be low. We mock the judge to return 0.2.
        """
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_get_llm.return_value = mock_llm
        mock_llm.with_structured_output.return_value = mock_structured
        mock_structured.invoke.return_value = make_mock_judge_score(
            faithfulness=0.2,
            overall_score=0.35,
            issues=["Answer claims 60-day return policy but context says 30 days"],
        )

        judge = LLMJudge()
        result = judge.evaluate(
            question="What is the return period?",
            context="Items can be returned within 30 days.",
            answer="You can return items within 60 days.",   # hallucinated!
        )

        assert result.faithfulness < 0.5
        assert len(result.issues) > 0
