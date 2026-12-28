import pandas as pd
from sklearn.model_selection import train_test_split


class TransformerDataset:

    def __init__(self, dataset_path):

        self.dataset_path = dataset_path

        self.label_mapping = {
            "Negative": 0,
            "Positive": 1
        }

    def prepare_data(self):

        print("\nLoading dataset...")

        df = pd.read_csv(self.dataset_path)

        # Keep only required columns
        df = df[["INDIC REVIEW", "LABEL", "SPLIT"]]

        # Remove missing values
        df = df.dropna(
            subset=["INDIC REVIEW", "LABEL", "SPLIT"]
        )

        # Remove empty reviews
        df["INDIC REVIEW"] = df["INDIC REVIEW"].astype(str).str.strip()

        df = df[df["INDIC REVIEW"] != ""]

        # Normalize labels
        df["LABEL"] = df["LABEL"].astype(str).str.strip().str.capitalize()

        # Keep only binary sentiment labels
        df = df[df["LABEL"].isin(["Positive", "Negative"])]

        # Separate original test and validation portions
        test_data = df[df["SPLIT"].str.lower() == "test"].copy()

        validation_data = df[
            df["SPLIT"].str.lower() == "validation"
        ].copy()

        # Create training and internal evaluation portions
        train_data, internal_test = train_test_split(
            test_data,
            test_size=0.20,
            random_state=42,
            stratify=test_data["LABEL"]
        )

        # Convert sentiment labels to numbers
        for data in [train_data, internal_test, validation_data]:

            data["label"] = data["LABEL"].map(
                self.label_mapping
            )

        print("\nDataset preparation completed!")

        print("\nTraining samples:", len(train_data))
        print("Internal test samples:", len(internal_test))
        print("Validation samples:", len(validation_data))

        print("\nLabel mapping:")
        print(self.label_mapping)

        return (
            train_data,
            internal_test,
            validation_data
        )