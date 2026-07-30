import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Steel Property Predictor", page_icon="🔩", layout="centered")

# ---- Load the trained model bundle ----
raw = joblib.load('steel_rf_model.pkl')

# Handle both formats: a plain model, or a dict bundle with feature/target info
if isinstance(raw, dict):
    model    = raw['model']
    features = raw['features']
    targets  = raw['targets']
else:
    model    = raw
    features = ['Fe', 'c', 'mn', 'si', 'cr', 'ni', 'mo', 'v', 'n', 'nb', 'co', 'w', 'al', 'ti']
    targets  = ['yield strength', 'tensile strength', 'elongation']

# ---- Page header ----
st.title("🔩 Steel Mechanical Properties Predictor")
st.write(
    "Enter the chemical composition (in weight %) below and click **Predict** "
    "to estimate the steel's mechanical properties using a Random Forest model."
)

# ---- Input fields (two columns) ----
cols = st.columns(2)
inputs = {}
for i, feat in enumerate(features):
    with cols[i % 2]:
        inputs[feat] = st.number_input(feat, value=0.0, format="%.4f")

# ---- Predict ----
if st.button("Predict", type="primary"):
    X = np.array([[inputs[f] for f in features]])
    preds = model.predict(X)[0]

    st.success("Predicted mechanical properties:")
    result_cols = st.columns(len(targets))
    for col, name, val in zip(result_cols, targets, preds):
        unit = "%" if "elongation" in name.lower() else "MPa"
        col.metric(label=name.title(), value=f"{val:.2f} {unit}")

    st.caption(
        "Note: Elongation is harder to predict from composition alone because it also "
        "depends on heat treatment and processing history not present in the dataset."
    )

st.divider()
st.caption("Built with Random Forest • scikit-learn • Streamlit")
