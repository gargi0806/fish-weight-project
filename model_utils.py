from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_URL = "https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Fish.csv"
NUMERIC_FEATURES = ["Length1", "Length2", "Length3", "Height", "Width"]
FEATURES = ["Species"] + NUMERIC_FEATURES
TARGET = "Weight"
ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "best_model.joblib"


def load_dataset():
    """Load and validate the source dataset."""
    df = pd.read_csv(DATA_URL)
    required = FEATURES + [TARGET]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    clean = df[required].dropna().copy()
    clean = clean[clean[TARGET] > 0]
    if clean.empty:
        raise ValueError("No valid positive-weight records were found.")
    return clean


def build_models():
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }


def build_pipeline(estimator):
    preprocessor = ColumnTransformer(
        [
            ("species", OneHotEncoder(handle_unknown="ignore"), ["Species"]),
            ("measurements", "passthrough", NUMERIC_FEATURES),
        ]
    )
    return Pipeline([("prep", preprocessor), ("model", estimator)])


def validate_measurements(values, ranges):
    """Return user-facing validation messages for one fish measurement record."""
    issues = []
    for feature in NUMERIC_FEATURES:
        value = float(values[feature])
        low, high = ranges[feature]
        if value <= 0:
            issues.append(f"{feature} must be greater than zero.")
        elif value < low or value > high:
            issues.append(
                f"{feature} ({value:g} cm) is outside the dataset range "
                f"({low:.2f}–{high:.2f} cm). Treat the estimate cautiously."
            )

    lengths = [float(values[name]) for name in ("Length1", "Length2", "Length3")]
    if not lengths[0] <= lengths[1] <= lengths[2]:
        issues.append("Check the length inputs: Length1 ≤ Length2 ≤ Length3 is expected.")
    return issues


def train_and_evaluate():
    """Choose a model using CV on training data, evaluate once, then refit all data."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    data = load_dataset()
    X, y = data[FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    candidates = {}
    for name, estimator in build_models().items():
        pipeline = build_pipeline(estimator)
        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=None,
        )
        rows.append(
            {
                "Model": name,
                "CV RMSE mean (g)": -scores.mean(),
                "CV RMSE std (g)": scores.std(),
            }
        )
        candidates[name] = estimator

    comparison = pd.DataFrame(rows).sort_values("CV RMSE mean (g)")
    best_name = comparison.iloc[0]["Model"]
    evaluation_model = build_pipeline(candidates[best_name])
    evaluation_model.fit(X_train, y_train)
    test_predictions = evaluation_model.predict(X_test)

    metrics = {
        "Selected model": best_name,
        "MAE (g)": mean_absolute_error(y_test, test_predictions),
        "RMSE (g)": mean_squared_error(y_test, test_predictions) ** 0.5,
        "R2": r2_score(y_test, test_predictions),
    }

    # Refit the selected model on all available cleaned records for app use.
    final_model = build_pipeline(candidates[best_name])
    final_model.fit(X, y)
    return data, final_model, comparison, metrics, X_test, y_test, test_predictions
