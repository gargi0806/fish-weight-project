# Fish Weight Prediction

A refreshed machine-learning project for estimating fish weight from species and body measurements. It includes a Jupyter notebook for the full analysis, a model-comparison script, and an interactive Streamlit application.

## Dataset
- Source: [YBI Foundation Fish Market dataset](https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Fish.csv)
- Target: `Weight` (grams)
- Inputs: `Species`, `Length1`, `Length2`, `Length3`, `Height`, and `Width`
- Measurements are in centimetres. Rows with missing required fields or non-positive weight are excluded from modeling.
- `Category` is retained in the source dataset but not used as a model feature.

## Project files
- `Fish_Weight_Prediction.ipynb` — data inspection, EDA, model comparison, evaluation, and sample prediction.
- `train_model.py` — reproducible train/test comparison of four regression algorithms.
- `app.py` — interactive Streamlit prediction interface.
- `requirements.txt` — Python dependencies.

## Run locally
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Open the notebook with:
```bash
jupyter notebook
```

The scripts download the CSV from the public dataset URL at runtime, so an internet connection is required.

## Evaluation
The notebook and training script calculate MAE, RMSE, and R² on a held-out test split. Run the code to obtain the current metrics; this README intentionally does not claim a precomputed score.

## Limitations
This is a small historical dataset. Predictions are educational estimates, may not generalize to other fish populations, and are unreliable when inputs fall outside the training-data range. Use a calibrated scale for actual weight measurement.

## Tech stack
Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter, Streamlit.
