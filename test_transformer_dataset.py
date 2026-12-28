from modules.transformer_dataset import TransformerDataset


DATASET_PATH = "kannada_sentiment_dataset.csv"


def main():

    dataset = TransformerDataset(DATASET_PATH)

    train_data, internal_test, validation_data = (
        dataset.prepare_data()
    )

    print("\nSample training record:")

    print(
        train_data[
            ["INDIC REVIEW", "LABEL", "label"]
        ].head()
    )


if __name__ == "__main__":
    main()