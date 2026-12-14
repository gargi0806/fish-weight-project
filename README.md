# Fish Weight Prediction

A refreshed machine-learning project for estimating fish weight from species and body measurements. It includes a Jupyter notebook for the full analysis, a model-comparison script, and an interactive Streamlit application.

## 🚀 Deploy the app online

**No local setup is required to use the hosted app.** Deploy this repository to Streamlit Community Cloud:

[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=gargi0806/fish-weight-project&branch=main&mainModule=app.py)

1. Open the deployment link above and sign in to Streamlit Community Cloud with GitHub.
2. Select repository `gargi0806/fish-weight-project`, branch `main`, and main file path `app.py`.
3. Select **Deploy**. Streamlit will install `requirements.txt` and publish the app.
4. Once deployment finishes, copy the public app URL and add it to your portfolio.

The first deployment requires you to authorize Streamlit Community Cloud to access the GitHub repository. I cannot complete that third-party sign-in or accept permissions on your behalf.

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

## Run locally (optional)
Local execution is not needed for the hosted application. For development only:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Evaluation
The notebook and training script calculate MAE, RMSE, and R² on a held-out test split. Run the code to obtain the current metrics; this README intentionally does not claim a precomputed score.

## Limitations
This is a small historical dataset. Predictions are educational estimates, may not generalize to other fish populations, and are unreliable when inputs fall outside the training-data range. Use a calibrated scale for actual weight measurement.

## Tech stack
Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter, Streamlit.
