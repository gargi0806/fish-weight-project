# Fish Weight Prediction 🐟

A regression-based machine-learning project that estimates fish weight (in grams) from species and body measurements. The repository includes exploratory data analysis, a comparison of regression models, a Streamlit prediction interface, and a reproducible evaluation script.

## Project overview

The goal is to explore how fish species and physical measurements relate to weight, then train regression models to estimate weight from those inputs.

**Input features**
- Species
- Length 1, Length 2, and Length 3 (cm)
- Height (cm)
- Width (cm)

**Prediction target:** Weight (g)

## Dataset

The project uses the [YBI Foundation Fish Market dataset](https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Fish.csv).

- 159 source records across 7 species.
- Rows with missing model fields or non-positive target weights are excluded during model preparation.
- The dataset is loaded from its source URL, so an internet connection is required when running the notebook, training script, or app.

## Exploratory data analysis

The following charts are descriptive views of the source dataset. They are not model-performance results.

### Records by species
![Records by species](docs/species_counts.svg)

### Weight distribution
![Weight distribution](docs/weight_distribution.svg)

### Length 3 vs weight
![Length 3 vs weight](docs/length3_vs_weight.svg)

## Model development

The notebook and training script compare four regression approaches:

1. Linear Regression
2. Random Forest Regressor
3. Extra Trees Regressor
4. Gradient Boosting Regressor

The categorical **Species** feature is one-hot encoded. Numeric measurements are passed through the preprocessing pipeline. Evaluation uses a reproducible 80/20 train-test split with **random_state=42**.

### Evaluation metrics

- **MAE (Mean Absolute Error):** average absolute prediction error, in grams. Lower is better.
- **RMSE (Root Mean Squared Error):** penalizes larger errors more strongly, in grams. Lower is better.
- **R²:** proportion of target variance explained by the model. Values closer to 1 generally indicate a better fit.

No performance score is hard-coded in this README. Generate the metrics locally using the instructions below so reported values correspond to the current dataset and code.

## Run model evaluation

```bash
pip install -r requirements.txt
python train_model.py
```

The script selects the model with the lowest RMSE on the held-out test split and creates an **artifacts/** folder containing:

| Output | Description |
|---|---|
| model_metrics.csv | MAE, RMSE, and R² for all four models |
| test_predictions.csv | Test-set features, actual weights, predicted weights, and residuals |
| actual_vs_predicted.png | Scatter plot comparing actual and predicted weights |
| residual_distribution.png | Distribution of test-set residuals |
| feature_importance.csv | Feature importance values when the selected model supports them |
| feature_importance.png | Feature importance chart when supported |
| best_model.joblib | Serialized best pipeline from this run |

The selected model is based on this particular split. For a stronger assessment, use cross-validation and evaluate on additional unseen data before making claims about generalization.

## Run the Streamlit application

```bash
streamlit run app.py
```

Choose a fish species, enter the five measurements in centimetres, and select **Predict fish weight** to view an estimated weight.

## Repository structure

```text
fish-weight-project/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── Fish_Weight_Prediction.ipynb
├── data/
│   ├── README.md
│   └── sample_fish_inputs.csv
├── docs/
│   ├── EDA_NOTES.md
│   ├── species_counts.svg
│   ├── weight_distribution.svg
│   └── length3_vs_weight.svg
└── models/
    └── .gitkeep
```

Generated evaluation files are saved locally in **artifacts/** and are not intended to be committed as source files.

## Limitations

- This is a small, historical dataset; results may not generalize to other fish populations, environments, or measurement practices.
- Predictions outside the ranges represented in the training data may be unreliable.
- Feature importance describes model behavior; it does not establish causation.
- A model estimate is not a substitute for weighing a fish using a calibrated scale.

## Sample inputs

The file **data/sample_fish_inputs.csv** provides illustrative rows showing the expected input format. They are examples, not verified observations or prediction results.

## Technologies

Python · Pandas · NumPy · Matplotlib · Scikit-learn · Streamlit · Jupyter Notebook
