from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from model_utils import ARTIFACT_DIR, train_and_evaluate


def main():
    ARTIFACT_DIR.mkdir(exist_ok=True)
    data, model, comparison, metrics, X_test, y_test, predictions = train_and_evaluate()

    comparison.to_csv(ARTIFACT_DIR / "cross_validation_comparison.csv", index=False)
    pd.DataFrame([metrics]).to_csv(ARTIFACT_DIR / "held_out_metrics.csv", index=False)
    joblib.dump(model, ARTIFACT_DIR / "best_model.joblib")

    prediction_output = X_test.copy()
    prediction_output["Actual Weight (g)"] = y_test
    prediction_output["Predicted Weight (g)"] = predictions
    prediction_output["Residual (g)"] = y_test - predictions
    prediction_output.to_csv(ARTIFACT_DIR / "test_predictions.csv", index=False)

    low = min(float(y_test.min()), float(predictions.min()))
    high = max(float(y_test.max()), float(predictions.max()))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, predictions, alpha=0.75)
    ax.plot([low, high], [low, high], linestyle="--", color="black")
    ax.set(xlabel="Actual weight (g)", ylabel="Predicted weight (g)",
           title=f"Actual vs predicted — {metrics['Selected model']}")
    fig.tight_layout()
    fig.savefig(ARTIFACT_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    residuals = y_test - predictions
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(residuals, bins=20, edgecolor="white")
    ax.axvline(0, linestyle="--", color="black")
    ax.set(xlabel="Residual (actual - predicted, g)", ylabel="Frequency",
           title="Held-out test residuals")
    fig.tight_layout()
    fig.savefig(ARTIFACT_DIR / "residual_distribution.png", dpi=160)
    plt.close(fig)

    estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        names = model.named_steps["prep"].get_feature_names_out()
        importance = pd.DataFrame(
            {"Feature": names, "Importance": estimator.feature_importances_}
        ).sort_values("Importance", ascending=False)
        importance.to_csv(ARTIFACT_DIR / "feature_importance.csv", index=False)
        plot_data = importance.head(12).sort_values("Importance")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(plot_data["Feature"], plot_data["Importance"])
        ax.set(xlabel="Feature importance", title="Feature importance (selected tree model)")
        fig.tight_layout()
        fig.savefig(ARTIFACT_DIR / "feature_importance.png", dpi=160)
        plt.close(fig)

    print("\nCross-validation comparison:")
    print(comparison.to_string(index=False))
    print("\nHeld-out test metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
    print(f"\nArtifacts saved in: {ARTIFACT_DIR.resolve()}")
    print("The saved app model is refitted on all valid records after model selection.")


if __name__ == "__main__":
    main()
