import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

def evaluate_classifier(
    fitted_model,
    X,
    y_true,
    threshold=0.50,
):
    if not 0<=threshold<=1:
        raise ValueError('threshold must be between 0 and 1')
    failure_probability = fitted_model.predict_proba(X)[:, 1]
    y_pred = (
            failure_probability >= threshold
    ).astype(int)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )
    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )
    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )
    roc_auc = roc_auc_score(
        y_true,
        failure_probability,
    )
    c_matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = c_matrix.ravel()
    inspection_rate = (
        y_pred.mean()
    )
    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "inspection_rate": float(
            inspection_rate
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
    return metrics

if __name__ == "__main__":
    class DummyProbabilityModel:
        def predict_proba(
            self,
            X,
        ):
            return np.array([
                [0.8, 0.2],
                [0.3, 0.7],
                [0.6, 0.4],
                [0.1, 0.9],
            ])
    X_dummy = np.zeros((4, 2))
    y_dummy = np.array([
        0,
        1,
        1,
        1,
    ])
    dummy_model = (
        DummyProbabilityModel()
    )
    result = evaluate_classifier(
        fitted_model=dummy_model,
        X=X_dummy,
        y_true=y_dummy,
        threshold=0.50,
    )
    print(result)