"""Tests for the sentiment predictor abstract contract."""

import pytest

from app.services.sentiment_service import SentimentPredictor


def test_predictor_requires_positive_probability_implementation():
    class IncompletePredictor(SentimentPredictor):
        name = "incomplete"

    with pytest.raises(TypeError, match="positive_probability"):
        IncompletePredictor()


def test_complete_predictor_can_be_instantiated():
    class CompletePredictor(SentimentPredictor):
        name = "complete"

        def positive_probability(self, text: str) -> float:
            return 0.5

    predictor = CompletePredictor()

    assert predictor.positive_probability("text") == 0.5
