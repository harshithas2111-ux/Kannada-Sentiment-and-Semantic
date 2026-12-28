import pandas as pd


df = pd.read_csv(
    "kannada_sentiment_dataset.csv"
)


print("\n===== SPLIT DISTRIBUTION =====")

print(
    df["SPLIT"].value_counts()
)


print("\n===== LABEL + SPLIT DISTRIBUTION =====")

print(
    pd.crosstab(
        df["SPLIT"],
        df["LABEL"]
    )
)