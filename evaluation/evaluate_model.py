import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# FILE PATHS
# ==========================================

DATASET_PATH = "kannada_sentiment_dataset.csv"
MODEL_PATH = "models/improved_ml_sentiment_model.pkl"
VECTORIZER_PATH = "models/improved_tfidf_vectorizer.pkl"


# ==========================================
# LOAD DATASET
# ==========================================

print("\n========================================")
print("     Kannada Sentiment Evaluation")
print("========================================\n")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully.")
print("Total records:", len(df))


# ==========================================
# REMOVE MISSING VALUES
# ==========================================

df = df.dropna(subset=["INDIC REVIEW", "LABEL"])

X = df["INDIC REVIEW"].astype(str)
y = df["LABEL"].astype(str)


# ==========================================
# LOAD MODEL
# ==========================================

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

print("Improved ML model loaded successfully.")


# ==========================================
# TRANSFORM TEXT
# ==========================================

X_vectorized = vectorizer.transform(X)


# ==========================================
# PREDICTION
# ==========================================

predictions = model.predict(X_vectorized)


# ==========================================
# ACCURACY
# ==========================================

accuracy = accuracy_score(y, predictions)

print("\n========================================")
print("           MODEL PERFORMANCE")
print("========================================")

print(f"\nAccuracy: {accuracy * 100:.2f}%")


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\nClassification Report:")
print("----------------------------------------")

print(
    classification_report(
        y,
        predictions,
        digits=4
    )
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y,
    predictions,
    labels=["Negative", "Positive"]
)

print("Confusion Matrix:")
print("----------------------------------------")
print(cm)


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n========================================")
print("           EVALUATION COMPLETE")
print("========================================")
