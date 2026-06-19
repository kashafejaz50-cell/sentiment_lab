"""
Evaluation utilities.
"""

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


def evaluate_model(y_true, y_pred):

    results = {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision_macro":
            precision_score(
                y_true,
                y_pred,
                average="macro"
            ),

        "recall_macro":
            recall_score(
                y_true,
                y_pred,
                average="macro"
            ),

        "f1_macro":
            f1_score(
                y_true,
                y_pred,
                average="macro"
            ),

        "f1_weighted":
            f1_score(
                y_true,
                y_pred,
                average="weighted"
            )
    }

    return results