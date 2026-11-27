import numpy as np
from src.evaluation import evaluate_classifier

class DummyProbabilityModel:
    def predict_proba(self, X):
        return np.array([
            [0.8, 0.2],
            [0.3, 0.7],
            [0.6, 0.4],
            [0.1, 0.9],
        ])

def test_evaluate_classifier_returns_correct_metrics():
    fitted_model = DummyProbabilityModel()
    X = np.zeros((4, 2))
    y_true = np.array([
        0,
        1,
        1,
        1,
    ])
    metrics = evaluate_classifier(
        fitted_model=fitted_model,
        X=X,
        y_true=y_true,
        threshold=0.50,
    )
    assert metrics["threshold"] == 0.50
    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == 1.0
    assert np.isclose(
        metrics["recall"],
        2 / 3,
    )
    assert metrics["f1"] == 0.8
    assert metrics["roc_auc"] == 1.0
    assert metrics["inspection_rate"] == 0.5
    assert metrics["true_negative"] == 1
    assert metrics["false_positive"] == 0
    assert metrics["false_negative"] == 1
    assert metrics["true_positive"] == 2