from flask import Flask, request, render_template
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load model + preprocessing
model   = joblib.load("xgboost_model.pkl")
scaler  = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form data
        input_data = request.form.to_dict()

        # Convert to DataFrame with correct column order
        df = pd.DataFrame([input_data])[features]

        # Convert to numeric
        df = df.apply(pd.to_numeric, errors='coerce')

        # Check for NaN after conversion
        if df.isnull().values.any():
            return render_template("index.html",
                prediction_text="❌ Error: Invalid input — please fill all fields correctly.")

        # Scale
        df_scaled = pd.DataFrame(
            scaler.transform(df),
            columns=features
        )

        # Predict
        prediction = model.predict(df_scaled)[0]
        proba      = model.predict_proba(df_scaled)[0][1]

        result = "🟥 Malade" if prediction == 1 else "🟩 Sain"

        return render_template("index.html",
            prediction_text=f"{result} | Probabilité: {proba:.2f}")

    except Exception as e:
        import traceback
        traceback.print_exc()
        return render_template("index.html",
            prediction_text=f"❌ Error: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)