import pandas as pd

df = pd.read_csv("disease_dataset.csv")
print("📋 Columns in your CSV:\n", list(df.columns))
print("\n🧾 First few rows:\n", df.head())
