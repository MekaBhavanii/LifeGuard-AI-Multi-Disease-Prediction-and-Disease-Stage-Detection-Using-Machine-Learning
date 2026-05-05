from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load('disease_prediction_model.pkl')
scaler = joblib.load('scaler.pkl')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    try:

        # Get form values
        age = float(request.form['age'])
        bp = float(request.form['bp'])
        sugar = float(request.form['sugar'])
        heart_rate = float(request.form['heart_rate'])
        cholesterol = float(request.form['cholesterol'])

        fever = int(request.form['fever'])
        cough = int(request.form['cough'])
        fatigue = int(request.form['fatigue'])

        weight_loss = int(request.form['weight_loss'])
        smoking = int(request.form['smoking'])

        # Convert input into array
        features = np.array([[
            age,
            bp,
            sugar,
            heart_rate,
            cholesterol,
            fever,
            cough,
            fatigue,
            weight_loss,
            smoking
        ]])

        # Scale input
        scaled_features = scaler.transform(features)

        # Predict disease
        prediction = model.predict(scaled_features)

        disease = prediction[0]

        # -----------------------------------
        # Disease Stage & Risk Level Logic
        # -----------------------------------

        if disease == "Cancer":

            if smoking == 1 and weight_loss == 1:
                stage = "Stage 4"
                risk = "Critical"

            else:
                stage = "Stage 2"
                risk = "High"


        elif disease == "Heart Disease":

            if bp > 160:
                stage = "Critical"
                risk = "High"

            else:
                stage = "Stage 2"
                risk = "Moderate"


        elif disease == "Diabetes":

            if sugar > 200:
                stage = "Severe"
                risk = "High"

            else:
                stage = "Moderate"
                risk = "Moderate"


        elif disease == "Kidney Disease":

            if bp > 150:
                stage = "Stage 4"
                risk = "High"

            else:
                stage = "Stage 2"
                risk = "Moderate"


        elif disease == "Liver Disease":

            if cholesterol > 250:
                stage = "Chronic"
                risk = "High"

            else:
                stage = "Initial"
                risk = "Moderate"


        elif disease == "Lung Disease":

            if cough == 1 and smoking == 1:
                stage = "Severe"
                risk = "Critical"

            else:
                stage = "Moderate"
                risk = "High"


        elif disease == "Healthy":

            stage = "None"
            risk = "Low"


        else:

            stage = "Unknown"
            risk = "Unknown"

        # -----------------------------------
        # Recommendations
        # -----------------------------------

        recommendations = {

            "Healthy":
            "Maintain healthy lifestyle and regular exercise.",

            "Diabetes":
            "Reduce sugar intake and monitor glucose levels.",

            "Heart Disease":
            "Consult cardiologist immediately.",

            "Kidney Disease":
            "Drink sufficient water and monitor kidney function.",

            "Liver Disease":
            "Avoid alcohol and oily foods.",

            "Lung Disease":
            "Avoid smoking and polluted environments.",

            "Cancer":
            "Consult oncologist immediately for advanced screening."
        }

        recommendation = recommendations.get(
            disease,
            "Consult doctor for further diagnosis."
        )

        # Send result to HTML page
        return render_template(
            'result.html',
            prediction=disease,
            stage=stage,
            risk=risk,
            recommendation=recommendation
        )

    except Exception as e:

        return f"Error Occurred: {str(e)}"


if __name__ == '__main__':
    app.run(debug=True)