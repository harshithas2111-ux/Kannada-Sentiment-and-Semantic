import pandas as pd

file_path = "kannada_sentiment_dataset.csv"

df = pd.read_csv(file_path)

print("\n===== DATASET INFORMATION =====")

print("\nColumn names:")
print(df.columns.tolist())

print("\nNumber of rows:")
print(len(df))

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset shape:")
print(df.shape)