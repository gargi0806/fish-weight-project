# Fish Weight Prediction 🐟

A machine-learning regression project that estimates fish weight (grams) from species and body measurements. It includes exploratory data analysis, cross-validated model selection, a Streamlit interface, and automated tests.

## Project overview

**Inputs:** Species, Length1, Length2, Length3, Height and Width (measurements in cm).  
**Target:** Weight (g).

The project explores the relationship between fish body measurements and weight, compares regression algorithms, and provides an interactive prediction interface.

## Dataset

Source: [YBI Foundation Fish Market dataset](https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Fish.csv).

- 159 source records across 7 species.
- Rows missing required fields and rows with non-positive target weights are excluded for modelling.
- The dataset is downloaded from its source URL when training; an internet connection is required if no saved model artifact is available.

## Exploratory data analysis

These charts describe the source data. They are not model performance results.

### Records by species
![Records by species](docs/species_counts.svg)

### Weight distribution
![Weight distribution](docs/weight_distribution.svg)

### Length 3 vs weight
![Length 3 vs weight](docs/length3_vs_weight.svg)

## Model development and evaluation

The training workflow compares:
- Linear Regression
- Random Forest Regressor
- Extra Trees Regressor
- Gradient Boosting Regressor

The categorical Species column is one-hot encoded. Numeric measurements are passed through the preprocessing pipeline.

### Evaluation methodology

1. Split the cleaned dataset into 80% training and 20% held-out test data (random_state=42).
2. Select the model using 5-fold cross-validation on the training split (ranking by mean RMSE).
3. Evaluate the selected model once on the held-out test split using MAE, RMSE and R².
4. Refit the selected model on all valid records and save that pipeline for the Streamlit app.

This separates model selection from final test evaluation. Scores are generated when the training script runs; no performance values are invented or hard-coded in this README.

- **MAE:** average absolute error in grams; lower is better.
- **RMSE:** root mean squared error in grams; lower is better and larger errors are penalized more.
- **R²:** coefficient of determination; closer to 1 generally indicates a better fit.

## Run locally

Use Python 3.10 or 3.11.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

The training script creates an artifacts/ directory containing:

| File | Purpose |
|---|---|
| best_model.joblib | Selected pipeline refitted on all valid records |
| cross_validation_comparison.csv | Mean and standard deviation of 5-fold CV RMSE |
| held_out_metrics.csv | MAE, RMSE, R² and selected model on the test split |
| test_predictions.csv | Held-out actual values, predictions and residuals |
| actual_vs_predicted.png | Held-out actual-versus-predicted plot |
| residual_distribution.png | Held-out residual distribution |
| feature_importance.csv/png | Feature importance for selected tree models |

The app loads the saved pipeline so its predictions use the same selected model. If no artifact exists (for example, on a fresh deployment), it runs the training workflow and creates the model on first launch.

## Input validation

The app warns when measurements fall outside the ranges observed in the dataset and blocks inconsistent length ordering. These checks improve user feedback; they do not guarantee that a prediction is accurate.

## Automated tests

```bash
pytest -q
python -m compileall -q app.py model_utils.py train_model.py
```

GitHub Actions runs syntax compilation and unit tests on pushes and pull requests.

## Repository structure

```text
fish-weight-project/
├── app.py
├── model_utils.py
├── train_model.py
├── requirements.txt
├── Fish_Weight_Prediction.ipynb
├── data/
│   ├── README.md
│   └── sample_fish_inputs.csv
├── docs/
│   ├── EDA_NOTES.md
│   ├── species_counts.svg
│   ├── weight_distribution.svg
│   └── length3_vs_weight.svg
├── tests/
│   └── test_model_utils.py
└── .github/workflows/ci.yml
```

## Limitations

- The source dataset is small and historical; results may not generalize to other fish populations or measurement conditions.
- Predictions outside the observed data ranges may be unreliable.
- Feature importance describes model behavior and does not establish causation.
- A prediction is an estimate, not a substitute for a calibrated scale.
- Cross-validation and one held-out split provide useful checks, but additional external data would be needed to establish broader generalization.

## Technologies

Python · Pandas · NumPy · Matplotlib · Scikit-learn · Streamlit · Joblib · Pytest · GitHub Actions · Jupyter Notebook

## Screenshots and demo

Add genuine screenshots of the running Streamlit app and a short screen recording after running it locally. Do not use illustrative mockups as evidence of a working prediction.
