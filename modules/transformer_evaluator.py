import torch
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from transformers import AutoTokenizer, AutoModelForSequenceClassification


class TransformerEvaluator:

    def __init__(self, model_path="models/kannada_transformer"):

        self.device = torch.device("cpu")

        print("Loading trained Transformer...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path
        )

        self.model.to(self.device)
        self.model.eval()

        print("Trained model loaded successfully!")

    def predict(self, texts):

        predictions = []
        confidences = []

        for text in texts:

            inputs = self.tokenizer(
                str(text),
                return_tensors="pt",
                truncation=True,
                padding="max_length",
                max_length=128
            )

            with torch.no_grad():

                outputs = self.model(**inputs)

                probabilities = torch.softmax(
                    outputs.logits,
                    dim=1
                )

                predicted_class = torch.argmax(
                    probabilities,
                    dim=1
                ).item()

                confidence = probabilities[0][predicted_class].item()

            predictions.append(predicted_class)
            confidences.append(confidence)

        return predictions, confidences

    def evaluate(self, dataframe, dataset_name):

        texts = dataframe["INDIC REVIEW"].tolist()

        actual = dataframe["label"].tolist()

        predictions, confidences = self.predict(texts)

        accuracy = accuracy_score(actual, predictions)

        print("\n" + "=" * 60)
        print(f"{dataset_name} EVALUATION")
        print("=" * 60)

        print(f"\nAccuracy: {accuracy * 100:.2f}%")

        print("\nClassification Report:")

        print(
            classification_report(
                actual,
                predictions,
                labels=[0, 1],
                target_names=["Negative", "Positive"],
                zero_division=0
            )
        )

        print("\nConfusion Matrix:")

        print(
            confusion_matrix(
                actual,
                predictions,
                labels=[0, 1]
            )
        )

        print("\nSample Predictions:")

        for i in range(min(5, len(texts))):

            actual_label = (
                "Positive" if actual[i] == 1 else "Negative"
            )

            predicted_label = (
                "Positive" if predictions[i] == 1 else "Negative"
            )

            print("\nText:", texts[i])
            print("Actual:", actual_label)
            print("Predicted:", predicted_label)
            print(f"Confidence: {confidences[i] * 100:.2f}%")

        return {
            "accuracy": accuracy,
            "actual": actual,
            "predictions": predictions,
            "confidences": confidences
        }