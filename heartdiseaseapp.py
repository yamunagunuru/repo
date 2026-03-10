import numpy as np
import pickle
import os
from flask import Flask, render_template, request

app = Flask(__name__)
app.name = "Heart Disease Prediction"

model = 'lrmodel.pkl'
if not os.path.exists(model):
    raise FileNotFoundError(f"Model {model} does not exist")

with open(model, 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        age = int(request.form.get('age'))
        sex = int(request.form.get('sex'))
        cp = int(request.form.get('cp'))
        trestbps = int(request.form.get('trestbps'))
        chol = int(request.form.get('chol'))
        fbs = int(request.form.get('fbs'))
        restecg = int(request.form.get('restecg'))
        thalach = int(request.form.get('thalach'))
        exang = int(request.form.get('exang'))
        oldpeak = float(request.form.get('oldpeak'))
        slope = int(request.form.get('slope'))
        ca = int(request.form.get('ca'))
        thal = int(request.form.get('thal'))

        input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                                thalach, exang, oldpeak, slope, ca, thal]])
        
        prediction = model.predict(input_data)
        if prediction[0] == 0:
            result = "No Heart Disease"
        else:
            result = "Suffering from a heart disease"
        return render_template('index.html', result=result)
    except Exception as e:
        return f"An error occurred: {e}"

if __name__ == "__main__":
    app.run(debug=True)
