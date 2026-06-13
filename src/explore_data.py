import pandas as pd

df = pd.read_csv("../data/ifood_df.csv")

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())