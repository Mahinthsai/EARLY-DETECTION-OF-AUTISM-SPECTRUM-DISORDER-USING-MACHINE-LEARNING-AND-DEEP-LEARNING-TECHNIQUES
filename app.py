from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

from xai import get_shap_values, get_lime_explanation

app = Flask(__name__)

# Load trained model
model = joblib.load("models/best_model.pkl")

# Label encoders (same structure as training)
label_encoders = {
    "Gender": LabelEncoder(),
    "Ethnicity": LabelEncoder(),
    "Jaundice": LabelEncoder(),
    "Autism": LabelEncoder(),
    "Country": LabelEncoder(),
    "Used_app_before": LabelEncoder(),
    "Age_desc": LabelEncoder(),
    "Relation": LabelEncoder()
}

# -------- Human-readable feature names --------
FEATURE_NAME_MAP = {
    "A1_Score": "Avoids eye contact",
    "A2_Score": "Difficulty focusing",
    "A3_Score": "Communication problems",
    "A4_Score": "Difficulty switching tasks",
    "A5_Score": "Conversation difficulty",
    "A6_Score": "Lack of imagination",
    "A7_Score": "Difficulty understanding intentions",
    "A8_Score": "Follows strict routines",
    "A9_Score": "Difficulty reading facial expressions",
    "A10_Score": "Difficulty in social situations",
    "Age": "Age",
    "Gender": "Gender",
    "Ethnicity": "Ethnicity",
    "Jaundice": "Jaundice at birth",
    "Autism": "Family history of Autism",
    "Country": "Country of residence",
    "Used_app_before": "Used screening app before",
    "Result": "Screening score",
    "Age_desc": "Age category",
    "Relation": "Relation of respondent"
}

# ---------- Helper functions ----------

def yes_no_to_int(value):
    return 1 if value.lower() == "yes" else 0


def encode_categorical(df):
    for col, encoder in label_encoders.items():
        df[col] = encoder.fit_transform(df[col])
    return df


# ---------- Routes ----------

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.form

    # -------- Input mapping --------
    input_data = {
        "A1_Score": yes_no_to_int(data["eye_contact"]),
        "A2_Score": yes_no_to_int(data["focus_problem"]),
        "A3_Score": yes_no_to_int(data["communication"]),
        "A4_Score": yes_no_to_int(data["task_switch"]),
        "A5_Score": yes_no_to_int(data["conversation"]),
        "A6_Score": yes_no_to_int(data["imagination"]),
        "A7_Score": yes_no_to_int(data["intention"]),
        "A8_Score": yes_no_to_int(data["routine"]),
        "A9_Score": yes_no_to_int(data["facial_expression"]),
        "A10_Score": yes_no_to_int(data["social_situation"]),

        "Age": int(data["age"]),
        "Gender": data["gender"],
        "Ethnicity": data["ethnicity"],
        "Jaundice": data["jaundice"],
        "Autism": data["family_autism"],
        "Country": data["country"],
        "Used_app_before": data["used_app_before"],
        "Result": int(data["result"]),
        "Age_desc": data["age_desc"],
        "Relation": data["relation"]
    }

    # Create DataFrame
    input_df = pd.DataFrame([input_data])
    input_df = encode_categorical(input_df)

    # -------- Prediction --------
    prediction = model.predict(input_df)[0]
    confidence = model.predict_proba(input_df).max()

    output = "Yes (ASD Detected)" if prediction == 1 else "No (ASD Not Detected)"

    # -------- Explainable AI --------
    shap_values = get_shap_values(input_df)
    lime_explanation = get_lime_explanation(input_df)

    # -------- SAFE SHAP HANDLING --------
    if isinstance(shap_values, list):
        shap_array = np.array(shap_values[0])
    else:
        shap_array = np.array(shap_values)

    shap_array = shap_array.reshape(-1)

    shap_result = sorted(
        [
            (FEATURE_NAME_MAP.get(col, col), val)
            for col, val in zip(input_df.columns, shap_array)
        ],
        key=lambda x: abs(float(x[1])),
        reverse=True
    )[:5]

    # -------- Map LIME feature names --------
    mapped_lime = []
    for feature, value in lime_explanation:
        for key, readable in FEATURE_NAME_MAP.items():
            if key in feature:
                feature = readable
                break
        mapped_lime.append((feature, value))

    return render_template(
        "index.html",
        prediction_text=f"Prediction: {output}",
        confidence_text=f"Confidence: {confidence:.2f}",
        shap_explanation=shap_result,
        lime_explanation=mapped_lime
    )


if __name__ == "__main__":
    app.run(debug=True)
