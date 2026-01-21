from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the saved model (includes the scaler within the pipeline)
model = joblib.load('model/breast_cancer_model.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect inputs from the form
        features = [
            float(request.form['radius_mean']),
            float(request.form['texture_mean']),
            float(request.form['perimeter_mean']),
            float(request.form['area_mean']),
            float(request.form['smoothness_mean'])
        ]
        
        # Convert to DataFrame with feature names matching the training set
        cols = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness']
        input_df = pd.DataFrame([features], columns=cols)
        
        # Make prediction (0: Malignant, 1: Benign)
        prediction = model.predict(input_df)[0]
        result = "Benign" if prediction == 1 else "Malignant"
        color = "#28a745" if prediction == 1 else "#dc3545" 
        
        return render_template('index.html', prediction=result, color=color)
    except Exception as e:
        return render_template('index.html', prediction=f"Error: {str(e)}")

if __name__ == '__main__':
    # This part is CRITICAL for Render deployment
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
