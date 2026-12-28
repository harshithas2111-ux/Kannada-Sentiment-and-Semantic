import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


class ImprovedMLSentimentAnalyzer:

    def __init__(self):

        # Word-level TF-IDF
        self.word_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True
        )

        # Character-level TF-IDF
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            min_df=1,
            sublinear_tf=True
        )

        # Combine word + character features
        self.vectorizer = FeatureUnion([
            ("word", self.word_vectorizer),
            ("char", self.char_vectorizer)
        ])

        # Logistic Regression classifier
        self.model = LogisticRegression(
            max_iter=2000,
            random_state=42
        )

    def train(self, dataset_path):

        print("\n===== LOADING DATASET =====")

        df = pd.read_csv(dataset_path)

        # Remove missing text/labels
        df = df.dropna(
            subset=["INDIC REVIEW", "LABEL"]
        )

        # Use only original TEST portion
        test_df = df[
            df["SPLIT"] == "test"
        ].copy()

        # Keep validation separate
        validation_df = df[
            df["SPLIT"] == "validation"
        ].copy()

        print("\n===== DATASET INFORMATION =====")

        print(
            f"Total usable records: {len(df)}"
        )

        print("\nTraining source:")
        print(
            test_df["LABEL"].value_counts()
        )

        print("\nValidation source:")
        print(
            validation_df["LABEL"].value_counts()
        )

        # Input and labels
        X = test_df["INDIC REVIEW"]
        y = test_df["LABEL"]

        # Internal train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        print("\nTraining records:", len(X_train))
        print("Testing records:", len(X_test))

        # --------------------------------------------------
        # FEATURE EXTRACTION
        # --------------------------------------------------

        print("\nCreating word + character TF-IDF features...")

        X_train_features = self.vectorizer.fit_transform(
            X_train
        )

        X_test_features = self.vectorizer.transform(
            X_test
        )

        print(
            "\nCombined training feature shape:",
            X_train_features.shape
        )

        print(
            "Combined testing feature shape:",
            X_test_features.shape
        )

        # --------------------------------------------------
        # MODEL TRAINING
        # --------------------------------------------------

        print("\nTraining improved Logistic Regression model...")

        self.model.fit(
            X_train_features,
            y_train
        )

        # --------------------------------------------------
        # TEST EVALUATION
        # --------------------------------------------------

        y_pred = self.model.predict(
            X_test_features
        )

        accuracy = accuracy_score(
            y_test,
            y_pred
        )

        print("\n===== IMPROVED ML EVALUATION =====")

        print(
            f"\nAccuracy: {accuracy * 100:.2f}%"
        )

        print("\nClassification Report:")

        print(
            classification_report(
                y_test,
                y_pred
            )
        )

        print("\nConfusion Matrix:")

        print(
            confusion_matrix(
                y_test,
                y_pred
            )
        )

        # --------------------------------------------------
        # VALIDATION EVALUATION
        # --------------------------------------------------

        X_validation = validation_df[
            "INDIC REVIEW"
        ]

        y_validation = validation_df[
            "LABEL"
        ]

        X_validation_features = self.vectorizer.transform(
            X_validation
        )

        validation_pred = self.model.predict(
            X_validation_features
        )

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
                validation_pred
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

        text_features = self.vectorizer.transform(
            [text]
        )

        prediction = self.model.predict(
            text_features
        )[0]

        probabilities = self.model.predict_proba(
            text_features
        )[0]

        confidence = max(probabilities)

        return prediction, confidence

    def save_model(
        self,
        model_path,
        vectorizer_path
    ):

        joblib.dump(
            self.model,
            model_path
        )

        joblib.dump(
            self.vectorizer,
            vectorizer_path
        )

        print(
            "\nImproved model saved successfully."
        )

    def load_model(self, model_path, vectorizer_path):

        self.model = joblib.load(model_path)

        self.vectorizer = joblib.load(vectorizer_path)

        print("\nImproved ML model loaded successfully.")