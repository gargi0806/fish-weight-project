import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor

URL = "https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Fish.csv"
NUMERIC = ["Length1", "Length2", "Length3", "Height", "Width"]
FEATURES = ["Species"] + NUMERIC

def main():
    df = pd.read_csv(URL)
    df = df[FEATURES + ["Weight"]].dropna()
    df = df[df["Weight"] > 0]
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["Weight"], test_size=0.2, random_state=42
    )
    prep = ColumnTransformer([
        ("species", OneHotEncoder(handle_unknown="ignore"), ["Species"]),
        ("measurements", "passthrough", NUMERIC)
    ])
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42)
    }
    rows = []
    for name, estimator in models.items():
        pipe = Pipeline([("prep", prep), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({"Model": name, "MAE (g)": mean_absolute_error(y_test, pred),
                     "RMSE (g)": mean_squared_error(y_test, pred) ** 0.5,
                     "R2": r2_score(y_test, pred)})
    print(pd.DataFrame(rows).sort_values("RMSE (g)").to_string(index=False))

if __name__ == "__main__":
    main()
