import pandas as pd

df = pd.read_csv(
    "kannada_sentiment_dataset.csv"
)

print("\n" + "=" * 65)
print("ASPECT DATASET ANALYSIS")
print("=" * 65)

print("\n===== ASPECTS =====")

print(
    df["ASPECTS"]
    .value_counts()
    .head(30)
)

print("\n===== PRODUCT =====")

print(
    df["PRODUCT"]
    .value_counts()
    .head(20)
)

print("\n===== CATEGORY =====")

print(
    df["CATEGORY"]
    .value_counts()
    .head(20)
)

print("\n===== ASPECT COMBO =====")

print(
    df["ASPECT COMBO"]
    .value_counts()
    .head(30)
)

print("\n===== SAMPLE RECORDS =====")

print(
    df[
        [
            "INDIC REVIEW",
            "LABEL",
            "ASPECTS",
            "PRODUCT",
            "CATEGORY"
        ]
    ].head(20).to_string(index=False)
)