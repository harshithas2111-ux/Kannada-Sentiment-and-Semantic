import torch
from transformers import AutoModelForSequenceClassification


MODEL_NAME = "distilbert-base-multilingual-cased"


class KannadaTransformerModel:

    def __init__(self):

        self.device = torch.device("cpu")

        print("Loading pretrained Transformer model...")

        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            num_labels=2
        )

        self.model.to(self.device)

        print("Transformer model loaded successfully!")

    def get_model(self):

        return self.model

    def get_device(self):

        return self.device