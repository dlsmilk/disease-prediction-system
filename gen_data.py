import pandas as pd
import numpy as np
import random

# Symptoms list
symptoms = [
    "fever","cough","headache","sore_throat","fatigue","body_pain",
    "nausea","vomiting","diarrhea","chills","breathlessness",
    "chest_pain","loss_of_smell","loss_of_taste","skin_rash",
    "joint_pain","red_eyes","runny_nose","congestion","high_fever"
]

# Diseases with natural distribution probabilities
diseases = {
    "Flu": 0.25,
    "COVID-19": 0.20,
    "Dengue": 0.10,
    "Malaria": 0.10,
    "Typhoid": 0.10,
    "Pneumonia": 0.10,
    "Food Poisoning": 0.10,
    "Migraine": 0.05
}

def generate_row(disease):
    row = {}
    for s in symptoms:
        row[s] = 0  

    # Symptom profiles
    if disease == "Flu":
        active = ["fever","cough","headache","fatigue","body_pain","runny_nose","congestion","chills"]
    elif disease == "COVID-19":
        active = ["fever","cough","fatigue","headache","loss_of_smell","loss_of_taste",
                  "breathlessness","sore_throat","high_fever"]
    elif disease == "Dengue":
        active = ["fever","headache","joint_pain","skin_rash","high_fever","body_pain"]
    elif disease == "Malaria":
        active = ["fever","chills","nausea","vomiting","headache","high_fever","body_pain"]
    elif disease == "Typhoid":
        active = ["fever","fatigue","headache","diarrhea","nausea"]
    elif disease == "Pneumonia":
        active = ["fever","cough","breathlessness","chest_pain","high_fever"]
    elif disease == "Food Poisoning":
        active = ["nausea","vomiting","diarrhea","body_pain","fatigue"]
    elif disease == "Migraine":
        active = ["headache","nausea","vomiting","fatigue"]
    else:
        active = []

    # Set symptoms to 1 with some randomness
    for s in active:
        row[s] = 1

    # Add noise: 5–20% probability of random extra symptoms
    for s in symptoms:
        if row[s] == 0 and random.random() < 0.15:
            row[s] = 1

    row["Disease"] = disease
    return row

# Generate dataset
rows = []
num_rows = 500

disease_names = list(diseases.keys())
disease_probs = list(diseases.values())

for _ in range(num_rows):
    chosen_disease = np.random.choice(disease_names, p=disease_probs)
    row = generate_row(chosen_disease)
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv("disease_dataset.csv", index=False)

print("Dataset generated successfully → disease_dataset.csv")
