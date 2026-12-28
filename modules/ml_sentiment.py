import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


class MLSentimentAnalyzer:

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True
        )

        self.model = LogisticRegression(
            max_iter=1000,
            random_state=42
        )

    def train(self, dataset_path):

        print("\n===== LOADING DATASET =====")

        df = pd.read_csv(dataset_path)

        # Remove records with missing text or labels
        df = df.dropna(subset=["INDIC REVIEW", "LABEL"])

        # Use only the original TEST portion
        test_df = df[df["SPLIT"] == "test"].copy()

        # Validation data will be kept separate
        validation_df = df[df["SPLIT"] == "validation"].copy()

        print("\n===== DATASET INFORMATION =====")

        print(f"Total usable records: {len(df)}")

        print("\nOriginal split distribution:")
        print(df["SPLIT"].value_counts())

        print("\nTraining source distribution:")
        print(test_df["LABEL"].value_counts())

        print("\nValidation distribution:")
        print(validation_df["LABEL"].value_counts())

        # Text and labels
        X = test_df["INDIC REVIEW"]
        y = test_df["LABEL"]

        # Create our own training/testing split
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        print("\nTraining records:", len(X_train))
        print("Testing records:", len(X_test))

        # TF-IDF
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)

        print("\nTF-IDF training shape:", X_train_tfidf.shape)
        print("TF-IDF testing shape:", X_test_tfidf.shape)

        # Train model
        print("\nTraining Logistic Regression model...")

        self.model.fit(X_train_tfidf, y_train)

        # Predictions
        y_pred = self.model.predict(X_test_tfidf)

        # Evaluation
        accuracy = accuracy_score(y_test, y_pred)

        print("\n===== ML SENTIMENT EVALUATION =====")

        print(f"\nAccuracy: {accuracy * 100:.2f}%")

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                y_pred,
                target_names=["Negative", "Positive"]
            )
        )

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        # --------------------------------------------------
        # VALIDATION EVALUATION
        # --------------------------------------------------

        X_validation = validation_df["INDIC REVIEW"]
        y_validation = validation_df["LABEL"]

        X_validation_tfidf = self.vectorizer.transform(X_validation)

        validation_pred = self.model.predict(X_validation_tfidf)

        validation_accuracy = accuracy_score(
            y_validation,
            validation_pred
        )

        print("\n===== VALIDATION EVALUATION =====")

        print(
            f"\nValidation Accuracy: "
            f"{validation_accuracy * 100:.2f}%"
        )

        print("\nValidation Classification Report:")

        print(
            classification_report(
                y_validation,
                validation_pred,
                target_names=["Negative", "Positive"]
            )
        )

        print("\nValidation Confusion Matrix:")

        print(
            confusion_matrix(
                y_validation,
                validation_pred
            )
        )

    def predict(self, text):

        text_tfidf = self.vectorizer.transform([text])

        prediction = self.model.predict(text_tfidf)[0]

        probabilities = self.model.predict_proba(text_tfidf)[0]

        confidence = max(probabilities)

        return prediction, confidence

    def save_model(self, model_path, vectorizer_path):

        joblib.dump(self.model, model_path)

        joblib.dump(
            self.vectorizer,
            vectorizer_path
        )

        print("\nModel saved successfully.")

    def load_model(self, model_path, vectorizer_path):

        self.model = joblib.load(model_path)

        self.vectorizer = joblib.load(vectorizer_path)

        print("\nModel loaded successfully.")