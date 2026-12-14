# Fish Weight Prediction

A machine-learning project for estimating fish weight from species and body measurements. It includes a Jupyter notebook, model-comparison script, Streamlit app, and exploratory data analysis visuals.

## Dataset
Source: [YBI Foundation Fish Market CSV](https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Fish.csv). The charts in `docs/` are generated from this source dataset (not fabricated model results).

## Exploratory data analysis
### Records by species
![Records by species](docs/species_counts.svg)

### Weight distribution
![Weight distribution](docs/weight_distribution.svg)

### Length 3 vs weight
![Length 3 vs weight](docs/length3_vs_weight.svg)

These are descriptive dataset plots, not proof of prediction accuracy. Model performance must be established by running the notebook or `train_model.py` and reviewing its held-out test metrics.

## Sample input
`data/sample_fish_inputs.csv` contains example measurement rows for testing the input format. These rows are illustrative examples, not measured fish and not prediction outputs.

## Project files
- `Fish_Weight_Prediction.ipynb` — data inspection, EDA, model comparison, evaluation, and sample prediction.
- `train_model.py` — reproducible comparison of regression algorithms.
- `app.py` — interactive Streamlit predictor.
- `docs/*.svg` — dataset-derived EDA charts.
- `data/sample_fish_inputs.csv` — illustrative sample inputs.
- `requirements.txt` — dependencies.

## Run locally (optional)
Local execution is not required for reviewing the repository. For development only, install dependencies with `pip install -r requirements.txt` and run `streamlit run app.py`.

## Limitations
This is a small historical dataset. Predictions are educational estimates and may not generalize to other fish populations. Use a calibrated scale for actual weight measurement.
