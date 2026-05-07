import shap
import lime
import lime.lime_tabular
import numpy as np
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/best_model.pkl")

# Load dataset
data = pd.read_csv("data/Autism_Data.csv")

# Drop target column
X = data.drop("Class/ASD", axis=1)

# ---------------- FIX DATA FOR LIME ----------------
# Replace '?' with -1 and convert everything to numeric
X = X.replace("?", -1)

for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce").fillna(-1)

# ---------------- SHAP ----------------
shap_explainer = shap.TreeExplainer(model)

def get_shap_values(input_df):
    return shap_explainer.shap_values(input_df)

# ---------------- LIME (FINAL SAFE VERSION) ----------------
lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X.values.astype(float),
    feature_names=X.columns.tolist(),
    class_names=["No ASD", "ASD"],
    mode="classification",
    discretize_continuous=False
)

def get_lime_explanation(input_df):
    input_clean = input_df.copy()

    # Ensure numeric input
    for col in input_clean.columns:
        input_clean[col] = pd.to_numeric(input_clean[col], errors="coerce").fillna(-1)

    explanation = lime_explainer.explain_instance(
        input_clean.iloc[0].values.astype(float),
        model.predict_proba,
        num_features=5
    )
    return explanation.as_list()
