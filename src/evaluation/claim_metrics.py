
from __future__ import annotations

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

CLAIM_LABELS = [
    "supported",
    "unsupported",
    "contradicted"
]


def evaluate_claims(
    y_true: list[str],
    y_pred: list[str]
) -> dict:

    if len(y_true) != len(y_pred):
        raise ValueError(
            "Actual and predicted labels must have equal length."
        )

    if not y_true:
        raise ValueError("Evaluation dataset cannot be empty.")

    invalid = (
        set(y_true + y_pred) - set(CLAIM_LABELS)
    )

    if invalid:
        raise ValueError(
            f"Invalid classification labels: {invalid}"
        )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=CLAIM_LABELS,
            zero_division=0
        )
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i])
            }
            for i, label in enumerate(CLAIM_LABELS)
        },
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=CLAIM_LABELS
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=CLAIM_LABELS,
            zero_division=0,
            output_dict=True
        )
    }
