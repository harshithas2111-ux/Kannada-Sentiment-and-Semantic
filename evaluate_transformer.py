from modules.transformer_dataset import TransformerDataset
from modules.transformer_evaluator import TransformerEvaluator


DATASET_PATH = "kannada_sentiment_dataset.csv"


def main():

    print("Preparing evaluation datasets...")

    dataset = TransformerDataset(DATASET_PATH)

    train_data, internal_test, validation_data = (
        dataset.prepare_data()
    )

    evaluator = TransformerEvaluator()

    # Evaluate internal test data
    internal_results = evaluator.evaluate(
        internal_test,
        "INTERNAL TEST"
    )

    # Evaluate separate validation data
    validation_results = evaluator.evaluate(
        validation_data,
        "VALIDATION"
    )

    print("\n" + "=" * 60)
    print("TRANSFORMER PERFORMANCE SUMMARY")
    print("=" * 60)

    print(
        f"Internal Test Accuracy: "
        f"{internal_results['accuracy'] * 100:.2f}%"
    )

    print(
        f"Validation Accuracy: "
        f"{validation_results['accuracy'] * 100:.2f}%"
    )


if __name__ == "__main__":
    main()