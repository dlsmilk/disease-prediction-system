from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model + label encoder
model = pickle.load(open("disease_model.pkl", "rb"))
label_encoder = pickle.load(open("label_encoder.pkl", "rb"))

# Load symptoms from dataset
df = pd.read_csv("disease_dataset.csv")
symptoms = list(df.columns[:-1])   # all columns except Disease

@app.route('/')
def home():
    return render_template("index.html", symptoms=symptoms)

@app.route('/predict', methods=["POST"])
def predict():
    selected_symptoms = request.form.getlist("symptoms")

    # Convert selected symptoms into input vector
    input_vector = []
    for s in symptoms:
        input_vector.append(1 if s in selected_symptoms else 0)

    # Convert to numpy array
    input_vector = np.array(input_vector).reshape(1, -1)

    # Predict
    prediction_num = model.predict(input_vector)[0]
    prediction_label = label_encoder.inverse_transform([prediction_num])[0]

    return render_template("result.html", disease=prediction_label)

if __name__ == "__main__":
    app.run(debug=True)
