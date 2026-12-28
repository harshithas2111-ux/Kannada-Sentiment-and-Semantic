from modules.ml_sentiment import MLSentimentAnalyzer


# Create analyzer
analyzer = MLSentimentAnalyzer()


# Train using the dataset
print("Training ML model...\n")

analyzer.train(
    "kannada_sentiment_dataset.csv"
)


# Test sentences
test_sentences = [

    "ಈ ಉತ್ಪನ್ನ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ",

    "ನನಗೆ ಈ ಉತ್ಪನ್ನ ಇಷ್ಟವಾಗಲಿಲ್ಲ",

    "ಈ ಉತ್ಪನ್ನ ಸಾಮಾನ್ಯವಾಗಿದೆ",

    "ಈ ಸಿನಿಮಾ ಅದ್ಭುತವಾಗಿದೆ",

    "ಈ ಸೇವೆ ತುಂಬಾ ಕೆಟ್ಟದಾಗಿದೆ"
]


print("\n===== TESTING ML SENTIMENT =====")

for sentence in test_sentences:

    sentiment, confidence = analyzer.predict(
        sentence
    )

    print("\nInput:", sentence)

    print(
        "Predicted Sentiment:",
        sentiment
    )

    print(
        "Confidence:",
        f"{confidence * 100:.2f}%"
    )