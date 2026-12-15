from flask import Flask, render_template, request
import pandas as pd
import joblib
from pathlib import Path

app = Flask(__name__)

# Load trained deployment pipeline
MODEL_PATH = Path(__file__).resolve().parent / "churn_deployment_model.pkl"
model = joblib.load(MODEL_PATH)

# Original input features
FEATURES = [
    "Customer_Age",
    "Gender",
    "Dependent_count",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio"
]

INTEGER_FIELDS = [
    "Customer_Age",
    "Dependent_count",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Total_Revolving_Bal",
    "Total_Trans_Amt",
    "Total_Trans_Ct"
]

FLOAT_FIELDS = [
    "Credit_Limit",
    "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio"
]

CATEGORIES = {
    "Gender": ["F", "M"],
    "Education_Level": [
        "Unknown", "High School", "Graduate", "Uneducated",
        "College", "Doctorate", "Post-Graduate"
    ],
    "Marital_Status": ["Married", "Single", "Divorced", "Unknown"],
    "Income_Category": [
        "Less than $40K", "$40K - $60K", "$60K - $80K",
        "$80K - $120K", "$120K +", "Unknown"
    ],
    "Card_Category": ["Blue", "Silver", "Gold", "Platinum"]
}


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    probability = None
    error = None

    if request.method == "POST":
        try:
            input_data = {}

            for field in FEATURES:
                value = request.form.get(field)

                if field in INTEGER_FIELDS:
                    input_data[field] = int(value)
                elif field in FLOAT_FIELDS:
                    input_data[field] = float(value)
                else:
                    input_data[field] = value

            input_df = pd.DataFrame([input_data], columns=FEATURES)

            result = int(model.predict(input_df)[0])
            probabilities = model.predict_proba(input_df)[0]

            prediction = f"Class {result}"
            probability = round(float(max(probabilities)) * 100, 2)

        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        features=FEATURES,
        categories=CATEGORIES,
        prediction=prediction,
        probability=probability,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)