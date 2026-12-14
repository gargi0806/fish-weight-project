from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_URL = "https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Fish.csv"
NUMERIC = ["Length1", "Length2", "Length3", "Height", "Width"]
FEATURES = ["Species"] + NUMERIC
OUTPUT_DIR = Path("artifacts")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_URL)
    df = df[FEATURES + ["Weight"]].dropna()
    df = df[df["Weight"] > 0].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["Weight"], test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    rows = []
    fitted_models = {}

    for name, estimator in models.items():
        prep = ColumnTransformer(
            [
                ("species", OneHotEncoder(handle_unknown="ignore"), ["Species"]),
                ("measurements", "passthrough", NUMERIC),
            ]
        )
        pipe = Pipeline([("prep", prep), ("model", estimator)])
        pipe.fit(X_train, y_train)
        predictions = pipe.predict(X_test)

        rows.append(
            {
                "Model": name,
                "MAE (g)": mean_absolute_error(y_test, predictions),
                "RMSE (g)": mean_squared_error(y_test, predictions) ** 0.5,
                "R2": r2_score(y_test, predictions),
            }
        )
        fitted_models[name] = pipe

    results = pd.DataFrame(rows).sort_values("RMSE (g)")
    results.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    print("\nModel comparison (held-out test set):")
    print(results.to_string(index=False))

    best_name = results.iloc[0]["Model"]
    best_model = fitted_models[best_name]
    predictions = best_model.predict(X_test)

    prediction_output = X_test.copy()
    prediction_output["Actual Weight (g)"] = y_test
    prediction_output["Predicted Weight (g)"] = predictions
    prediction_output["Residual (g)"] = y_test - predictions
    prediction_output.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    # Actual vs predicted plot
    low = min(float(y_test.min()), float(predictions.min()))
    high = max(float(y_test.max()), float(predictions.max()))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, predictions, alpha=0.75)
    ax.plot([low, high], [low, high], linestyle="--", color="black")
    ax.set(
        xlabel="Actual weight (g)",
        ylabel="Predicted weight (g)",
        title=f"Actual vs predicted — {best_name}",
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    # Residual distribution
    residuals = y_test - predictions
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(residuals, bins=20, edgecolor="white")
    ax.axvline(0, linestyle="--", color="black")
    ax.set(
        xlabel="Residual (actual - predicted, g)",
        ylabel="Frequency",
        title=f"Test residuals — {best_name}",
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "residual_distribution.png", dpi=160)
    plt.close(fig)

    # Tree-based feature importance, when supported by the selected estimator
    estimator = best_model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        feature_names = best_model.named_steps["prep"].get_feature_names_out()
        importance = pd.DataFrame(
            {"Feature": feature_names, "Importance": estimator.feature_importances_}
        ).sort_values("Importance", ascending=False)
        importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

        plot_data = importance.head(12).sort_values("Importance")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(plot_data["Feature"], plot_data["Importance"])
        ax.set(
            xlabel="Feature importance",
            title=f"Top feature importances — {best_name}",
        )
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "feature_importance.png", dpi=160)
        plt.close(fig)

    joblib.dump(best_model, OUTPUT_DIR / "best_model.joblib")
    print(f"\nBest model by test RMSE: {best_name}")
    print(f"Evaluation files saved to: {OUTPUT_DIR.resolve()}")
    print("Note: test-set results are estimates for this split, not a guarantee of future performance.")


if __name__ == "__main__":
    main()
