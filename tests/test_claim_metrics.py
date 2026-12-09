
import pytest

from src.evaluation.claim_metrics import evaluate_claims


def test_three_class_evaluation():

    actual = [
        "supported",
        "unsupported",
        "contradicted",
        "supported"
    ]

    predicted = [
        "supported",
        "unsupported",
        "supported",
        "supported"
    ]

    result = evaluate_claims(actual, predicted)

    assert result["accuracy"] == 0.75

    assert result["confusion_matrix"] == [
        [2, 0, 0],
        [0, 1, 0],
        [1, 0, 0]
    ]

    assert "contradicted" in result["per_class"]


def test_invalid_labels():

    with pytest.raises(ValueError):

        evaluate_claims(
            ["supported"],
            ["unknown"]
        )


def test_unequal_lengths():

    with pytest.raises(ValueError):

        evaluate_claims(
            ["supported", "unsupported"],
            ["supported"]
        )


def test_empty_dataset():

    with pytest.raises(ValueError):

        evaluate_claims([], [])
