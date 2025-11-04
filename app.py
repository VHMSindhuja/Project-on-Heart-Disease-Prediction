from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Load your trained model
model = joblib.load('heart_disease_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')  # frontend HTML page

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        data = [float(x) for x in request.form.values()]
        features = np.array([data])

        # Model prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1] * 100

        # Unpack 13 input values
        age, sex, cp, trtbps, chol, fbs, restecg, thalachh, exng, oldpeak, slp, caa, thall = data

        # Rule-based medical risk factors
        risk_factors = []
        if trtbps > 130:
            risk_factors.append("High Blood Pressure (Normal: 90–120 mmHg)")
        if chol >= 240:
            risk_factors.append("High Cholesterol Level (Normal: <200 mg/dL)")
        if fbs >= 1:
            risk_factors.append("High Fasting Blood Sugar (Normal: <120 mg/dL)")
        if thalachh < 75:
            risk_factors.append("Low Maximum Heart Rate (Normal: 100–200 bpm)")
        if oldpeak >= 2.0:
            risk_factors.append("Abnormal ST Depression (Normal: 0.0–1.0)")
        if exng == 1:
            risk_factors.append("Exercise Induced Angina (Normal: No Angina)")

        # Count total risk conditions
        total_risks = len(risk_factors)

        # 🔍 Combine model + medical rule reasoning
        if prediction == 1 and total_risks >= 2:
            # Model predicts heart disease AND multiple risk factors confirm it
            status = "⚠️ Heart Disease Detected"
            message = "The model and medical indicators both show a high likelihood of heart disease."
        elif prediction == 1 and total_risks < 2:
            # Model predicts disease, but rules don't strongly confirm it
            status = "⚠️ Possible Heart Disease"
            message = "The model predicts heart disease, but only a few risk indicators are abnormal. Further medical testing is recommended."
        elif prediction == 0 and total_risks >= 3:
            # Model predicts healthy, but rules show warning
            status = "⚠️ Model Predicts Healthy, But Risk Factors Suggest Concern"
            message = "The model predicts no heart disease, but several indicators are outside normal range. Consult a doctor for confirmation."
        else:
            # Model and rules agree: healthy
            status = "✅ No Heart Disease Detected"
            message = "Both the model and risk factor analysis indicate a healthy heart."

        # Prepare final result
        result = {
            "status": status,
            "color": "red" if "⚠️" in status else "green",
            "probability": round(probability, 2),
            "message": message,
            "risk_factors": risk_factors
        }

        return render_template("predict.html", result=result)

    except Exception as e:
        return render_template("predict.html", result={"status": "Error", "message": str(e), "color": "gray"})

if __name__ == '__main__':
    app.run(debug=True)
