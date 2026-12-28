from modules.transformer_dataset import TransformerDataset
from transformer_data_loader import KannadaDataLoader
from modules.transformer_trainer import TransformerTrainer


DATASET_PATH = "kannada_sentiment_dataset.csv"


def main():

    print("Preparing dataset...")

    dataset = TransformerDataset(
        DATASET_PATH
    )

    (
        train_data,
        internal_test,
        validation_data
    ) = dataset.prepare_data()

    print("\nCreating training DataLoader...")

    loader_creator = KannadaDataLoader(
        batch_size=4,
        max_length=128
    )

    train_loader = loader_creator.create_loader(
        train_data,
        shuffle=True
    )

    print("\nInitializing improved Transformer trainer...")

    trainer = TransformerTrainer(
        epochs=3,
        learning_rate=2e-5,
        warmup_ratio=0.1
    )

    history = trainer.train(
        train_loader
    )

    print(
        "\nImproved Training History:"
    )

    for index, result in enumerate(history):

        print(
            f"Epoch {index + 1}: "
            f"Loss = {result['loss']:.4f}, "
            f"Accuracy = "
            f"{result['accuracy'] * 100:.2f}%"
        )

    print(
        "\nImproved Transformer training "
        "completed!"
    )


if __name__ == "__main__":
    main()