import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from catboost import Pool  # needed for inference with cat_features

# ===== Training-time columns (exact names/spelling) =====
CATEGORICAL_COLS = [
    "Sex", "Job", "Housing", "Saving accounts", "Checking account", "Purpose"
]
NUMERIC_COLS = [
    "Age", "Duration", "Credit amount"
]
EXPECTED_COLS = CATEGORICAL_COLS + NUMERIC_COLS
CAT_IDX = [EXPECTED_COLS.index(c) for c in CATEGORICAL_COLS]

# ===== Load pickle model (must be a CatBoostClassifier pickled earlier) =====
MODEL_PATH = "ml_model.pkl"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)

# ===== Dropdown option lists (shown in index.html) =====
SEX_OPTIONS = ["male", "female"]
JOB_OPTIONS = ["0", "1", "2", "3"]                  # adjust to your dataset if needed
HOUSING_OPTIONS = ["own", "rent", "free"]
SAVING_ACCOUNTS_OPTIONS = ["little", "moderate", "rich", "quite rich", "NaN"]
CHECKING_ACCOUNT_OPTIONS = ["little", "moderate", "rich", "none"]
PURPOSE_OPTIONS = [
    "car", "furniture/equipment", "radio/TV", "education", "business",
    "domestic appliances", "repairs", "vacation/others"
]

def render_form(*, prediction=None, probability=None, error_msg=None):
    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        error_msg=error_msg,
        sex_options=SEX_OPTIONS,
        job_options=JOB_OPTIONS,
        housing_options=HOUSING_OPTIONS,
        saving_accounts_options=SAVING_ACCOUNTS_OPTIONS,
        checking_account_options=CHECKING_ACCOUNT_OPTIONS,
        purpose_options=PURPOSE_OPTIONS,
    )

@app.route("/", methods=["GET"])
def index():
    return render_form()

def build_input_df(form):
    """Map form fields (capitalized names in your HTML) to training columns."""
    def to_num(v):
        try:
            return float(v)
        except:
            return np.nan

    data = {
        # categorical
        "Sex": [str(form.get("Sex", "")).strip()],
        "Job": [str(form.get("Job", "")).strip()],
        "Housing": [str(form.get("Housing", "")).strip()],
        "Saving accounts": [str(form.get("Saving accounts", "")).strip()],
        "Checking account": [str(form.get("Checking account", "")).strip()],
        "Purpose": [str(form.get("Purpose", "")).strip()],
        # numeric
        "Age": [to_num(form.get("Age"))],
        "Duration": [to_num(form.get("Duration"))],
        "Credit amount": [to_num(form.get("Credit amount"))],
    }
    X = pd.DataFrame(data)
    # enforce training order
    X = X.reindex(columns=EXPECTED_COLS)
    return X

@app.route("/predict", methods=["POST"])
def predict():
    try:
        X = build_input_df(request.form)

        # Basic validation
        if X.isnull().any().any():
            missing = X.columns[X.isnull().any()].tolist()
            return render_form(error_msg=f"Please fill all fields correctly. Missing/invalid: {missing}")

        # Tell CatBoost which columns are categorical at inference
        pool = Pool(X, cat_features=CAT_IDX)

        proba = float(model.predict_proba(pool)[0, 1])
        pred = int(model.predict(pool)[0])
        prediction = "Risky" if pred == 1 else "Not Risky"

        return render_form(prediction=prediction, probability=round(proba, 4))

    except Exception as e:
        return render_form(error_msg=f"Error while predicting: {e}")

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
