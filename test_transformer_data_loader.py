from modules.transformer_dataset import TransformerDataset
from transformer_data_loader import KannadaDataLoader


DATASET_PATH = "kannada_sentiment_dataset.csv"


def main():

    print("Preparing dataset...")

    dataset = TransformerDataset(DATASET_PATH)

    train_data, internal_test, validation_data = (
        dataset.prepare_data()
    )

    print("\nCreating Transformer DataLoader...")

    loader_creator = KannadaDataLoader(
        batch_size=4,
        max_length=128
    )

    train_loader = loader_creator.create_loader(
        train_data,
        shuffle=True
    )

    print("\nDataLoader created successfully!")

    batch = next(iter(train_loader))

    print("\nBatch details:")

    for key, value in batch.items():

        print(key, value.shape)

    print("\nFirst batch labels:")
    print(batch["labels"])

    print("\nTransformer tokenization test completed!")


if __name__ == "__main__":
    main()