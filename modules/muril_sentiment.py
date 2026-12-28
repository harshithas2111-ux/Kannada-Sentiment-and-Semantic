
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class MuRILSentimentAnalyzer:

    def __init__(self, model_path="models/muril_flask_model"):

        print("\nLoading MuRIL sentiment model...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path
        )

        self.model.eval()

        self.labels = {
            0: "Negative",
            1: "Positive"
        }

        print("MuRIL sentiment model loaded successfully!")

    def predict(self, text):

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        with torch.no_grad():

            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )[0]

        prediction_id = torch.argmax(probabilities).item()

        prediction = self.labels[prediction_id]

        confidence = probabilities[prediction_id].item()

        return prediction, round(confidence, 4)
