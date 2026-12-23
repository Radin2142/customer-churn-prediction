from pipeline.data_pipeline import data_prepare
from model.train import train_model, get_models, save_model
from evaluation.threshold_optimizer import optimize_threshold
from evaluation.evaluation import evaluate


def main():

    X_train, X_val, X_test, y_train, y_val, y_test = data_prepare()

    trained_models = {}

    # Model fit
    for name, model in get_models(X_train).items():
        trained_models[name] = train_model(
            model,
            X_train,
            y_train
        )

    costs = {}
    thresholds = {}

    # Finding best threshold and Evaluating
    for model_name, model in trained_models.items():

        if model_name != "Dummy":

            print(f"\n{'='*50}")
            print(f"Model: {model_name}")
            print(f"{'='*50}")

            # 1. Optimize threshold on validation set
            best_result, threshold_results = optimize_threshold(
                model=model,
                X_val=X_val,
                y_val=y_val,
                cost_fn=100,
                cost_fp=30
            )

            best_threshold = best_result["threshold"]

            print("Optimal Threshold:", best_threshold)
            print("Validation Cost:", best_result["total_cost"])

            costs[model_name] = best_result["total_cost"]
            thresholds[model_name] = best_threshold

            # 2. Evaluate on test set
            evaluate(
                model=model,
                X_test=X_test,
                y_test=y_test,
                version_name=f"{model_name}",
                directory="test",
                threshold=best_threshold,
                cost_fn=100,
                cost_fp=30
            )

    # Saving the cheapest model
    cheapest_model = min(costs, key=costs.get)

    save_model(
        model=trained_models[cheapest_model],
        threshold=thresholds[cheapest_model],
        model_name=cheapest_model
    )


if __name__ == "__main__":
    main()
