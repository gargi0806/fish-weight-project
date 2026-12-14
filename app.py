import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

DATA_URL = "https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Fish.csv"
NUMERIC = ["Length1", "Length2", "Length3", "Height", "Width"]
FEATURES = ["Species"] + NUMERIC

st.set_page_config(page_title="Fish Weight Predictor", page_icon="🐟", layout="centered")
st.title("🐟 Fish Weight Predictor")
st.write("Estimate fish weight from species and body measurements. Enter measurements in centimetres.")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_URL)

@st.cache_resource
def train_model():
    data = load_data()
    clean = data[FEATURES + ["Weight"]].dropna()
    clean = clean[clean["Weight"] > 0]
    prep = ColumnTransformer([
        ("species", OneHotEncoder(handle_unknown="ignore"), ["Species"]),
        ("measurements", "passthrough", NUMERIC)
    ])
    model = Pipeline([
        ("prep", prep),
        ("regressor", RandomForestRegressor(n_estimators=400, min_samples_leaf=2,
                                             random_state=42, n_jobs=-1))
    ])
    model.fit(clean[FEATURES], clean["Weight"])
    return model, clean

try:
    model, data = train_model()
    species = st.selectbox("Fish species", sorted(data["Species"].unique()))
    a, b = st.columns(2)
    with a:
        length1 = st.number_input("Length 1 (cm)", min_value=0.1, value=25.0, step=0.5)
        length2 = st.number_input("Length 2 (cm)", min_value=0.1, value=27.0, step=0.5)
        length3 = st.number_input("Length 3 (cm)", min_value=0.1, value=30.0, step=0.5)
    with b:
        height = st.number_input("Height (cm)", min_value=0.1, value=8.0, step=0.5)
        width = st.number_input("Width (cm)", min_value=0.1, value=4.0, step=0.5)
    if st.button("Predict fish weight", type="primary", use_container_width=True):
        sample = pd.DataFrame([{"Species": species, "Length1": length1, "Length2": length2,
                                "Length3": length3, "Height": height, "Width": width}])
        estimate = float(model.predict(sample)[0])
        st.metric("Estimated fish weight", f"{estimate:,.1f} g", f"{estimate/1000:.3f} kg")
        st.caption("Model estimate only. Accuracy may be poor for measurements outside the training data.")
    with st.expander("Explore the dataset"):
        st.write(f"{len(data)} usable records across {data['Species'].nunique()} species.")
        st.dataframe(data.head(20), use_container_width=True)
        st.bar_chart(data.groupby("Species")["Weight"].mean().sort_values(ascending=False))
except Exception as exc:
    st.error("Could not load or train the model. Check your internet connection and try again.")
    st.exception(exc)
