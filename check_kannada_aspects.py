import pandas as pd
import re


df = pd.read_csv(
    "kannada_sentiment_dataset.csv"
)

df = df.dropna(
    subset=["INDIC REVIEW", "ASPECTS"]
).reset_index(drop=True)


print("\n" + "=" * 70)
print("KANNADA REVIEW + DATASET ASPECT INSPECTION")
print("=" * 70)


# ---------------------------------------------------------
# Show reviews containing common aspect-related words
# ---------------------------------------------------------

search_terms = [
    "ಬೆಲೆ",
    "ಗುಣಮಟ್ಟ",
    "ಬ್ಯಾಟರಿ",
    "ಕ್ಯಾಮೆರಾ",
    "ಸೌಂಡ್",
    "ಬ್ಲೂಟೂತ್",
    "ಸಂಪರ್ಕ",
    "ವೈಫೈ",
    "ಆಹಾರ",
    "ಸುರಕ್ಷತೆ",
    "ಸ್ವಚ್ಛ",
    "ಸೇವೆ",
    "ಕಥೆ",
    "ನಟನೆ",
    "ಚಿತ್ರ",
    "ಬಣ್ಣ"
]


for term in search_terms:

    matches = df[
        df["INDIC REVIEW"]
        .astype(str)
        .str.contains(
            term,
            case=False,
            na=False
        )
    ]

    print("\n" + "-" * 70)
    print(f"TERM: {term}")
    print(f"MATCHES: {len(matches)}")

    if len(matches) > 0:

        for _, row in matches.head(5).iterrows():

            print("\nReview:")
            print(row["INDIC REVIEW"])

            print("Dataset Aspects:")
            print(row["ASPECTS"])

            print("Aspect Combo:")
            print(row["ASPECT COMBO"])

            print("Label:")
            print(row["LABEL"])


# ---------------------------------------------------------
# Show random Kannada reviews
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("RANDOM DATASET EXAMPLES")
print("=" * 70)

sample = df.sample(
    min(20, len(df)),
    random_state=42
)

for _, row in sample.iterrows():

    print("\nReview:")
    print(row["INDIC REVIEW"])

    print("Aspects:")
    print(row["ASPECTS"])

    print("Aspect Combo:")
    print(row["ASPECT COMBO"])

    print("Label:")
    print(row["LABEL"])