import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


MODEL_NAME = "distilbert-base-multilingual-cased"


class KannadaTransformerDataset(Dataset):

    def __init__(self, dataframe, tokenizer, max_length=128):

        self.texts = dataframe["INDIC REVIEW"].tolist()
        self.labels = dataframe["label"].tolist()

        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):

        return len(self.texts)

    def __getitem__(self, index):

        text = str(self.texts[index])
        label = int(self.labels[index])

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }


class KannadaDataLoader:

    def __init__(self, batch_size=4, max_length=128):

        self.batch_size = batch_size
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME
        )

    def create_loader(self, dataframe, shuffle=False):

        dataset = KannadaTransformerDataset(
            dataframe,
            self.tokenizer,
            self.max_length
        )

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle
        )

        return loader