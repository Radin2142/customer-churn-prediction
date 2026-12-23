import json
from pathlib import Path 
from sklearn.metrics import(
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

def evaluate(
    model, 
    X_test, 
    y_test, 
    directory="evaluations", 
    version_name="baseline_v.1", 
    threshold=0.5,
    cost_fn=100,
    cost_fp=20,
    positive_label=1
):

    # Output directory
    OUTPUT_DIR =  Path(f"./results/{directory}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH = OUTPUT_DIR / f"{version_name}.json"

    # Prediction scores
    if not hasattr(model, "predict_proba"):
        raise ValueError("Model must support predict_proba.")
    
    classes = model.classes_
    positive_idx = list(classes).index(positive_label)
    y_prob = model.predict_proba(X_test)[:, positive_idx]
    
    # Predictions
    y_pred = (y_prob >= threshold).astype(int)

    # Metrics
    precision = precision_score(y_test, y_pred, zero_division=0, pos_label=positive_label)

    recall = recall_score(y_test, y_pred, zero_division=0, pos_label=positive_label)

    f1 = f1_score(y_test, y_pred, zero_division=0, pos_label=positive_label)

    roc_auc = roc_auc_score(y_test, y_prob, labels=classes)

    pr_auc = average_precision_score(y_test, y_prob, pos_label=positive_label)

    confusion = confusion_matrix(y_test, y_pred)

    # Model name
    model_name = (model.steps[-1][1].__class__.__name__ if hasattr(model, "steps") else model.__class__.__name__)

    # Confusion matrix
    tn, fp, fn, tp = confusion.ravel()

    # Cost calculation
    total_cost = (fn*cost_fn + fp*cost_fp)

    # Results
    data = {
        "Model name": model_name,
        "Version name": version_name,
        "Threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,

        "cost configuration":{
            "cost of fn": cost_fn,
            "cost of fp": cost_fp
        },

        "total_cost": int(total_cost),

        "confusion matrix": {
            "False positive": int(fp),
            "True positive": int(tp),
            "True negative": int(tn),
            "False negative": int(fn)
        }
    }

    # Save results
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(data, file)
