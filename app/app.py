from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Fix path issue
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(base_dir, "models", "cancer_model.pkl")
scaler_path = os.path.join(base_dir, "models", "scaler.pkl")

model = pickle.load(open(model_path, 'rb'))
scaler = pickle.load(open(scaler_path, 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [float(x) for x in request.form.values()]
        
        if len(features) != 30:
            return render_template('index.html', prediction_text="Enter all 30 values")

        final_input = np.array(features).reshape(1, -1)
        scaled_input = scaler.transform(final_input)
        prediction = model.predict(scaled_input)

        result = "Malignant (Cancer)" if prediction[0] == 0 else "Benign (Safe)"

        return render_template('index.html', prediction_text=result)

    except:
        return render_template('index.html', prediction_text="Invalid input")

if __name__ == "__main__":
    app.run(debug=True)
    result = "Malignant (Cancer)" if prediction[0] == 0 else "Benign (Safe)"