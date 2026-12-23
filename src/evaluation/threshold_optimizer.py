
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def optimize_threshold(
    model,
    X_val,
    y_val,
    cost_fn,
    cost_fp,
    positive_label=1,
    thresholds=None
):

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "Model must support predict_proba. "
        )

    # Probability scores
    classes = model.classes_
    positive_idx = np.flatnonzero(classes == positive_label)

    if len(positive_idx) != 1:
        raise ValueError("Positive class not found in model.classes_.")

    y_prob = model.predict_proba(X_val)[:, positive_idx[0]]

    # Candidate thresholds
    if thresholds is None:
        thresholds = np.linspace(0, 1, 101)

    results = []

    for threshold in thresholds:

        y_pred = (y_prob >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val,
            y_pred,
            labels=[0, 1]
        ).ravel()

        total_cost = (
            fn * cost_fn +
            fp * cost_fp
        )

        results.append({
            "threshold": float(threshold),
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
            "total_cost": int(total_cost)
        })

    results_df = pd.DataFrame(results)

    # Find minimum cost
    best_idx = results_df["total_cost"].idxmin()

    best_result = results_df.loc[best_idx].to_dict()

    return best_result, results_df
