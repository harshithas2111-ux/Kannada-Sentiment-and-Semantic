from modules.combined_sentiment import CombinedSentimentAnalyzer


DATASET_PATH = "kannada_sentiment_dataset.csv"


# ==========================================
# CREATE ANALYZER
# ==========================================

analyzer = CombinedSentimentAnalyzer(
    DATASET_PATH
)


# ==========================================
# TEST SENTENCES
# ==========================================

test_sentences = [

    "ಈ ಉತ್ಪನ್ನ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ",

    "ಈ ಉತ್ಪನ್ನದ ಗುಣಮಟ್ಟ ತುಂಬಾ ಉತ್ತಮವಾಗಿದೆ",

    "ಈ ಸೇವೆ ನನಗೆ ತುಂಬಾ ಇಷ್ಟವಾಯಿತು",

    "ಈ ಉತ್ಪನ್ನ ಅದ್ಭುತವಾಗಿದೆ",

    "ಈ ಉತ್ಪನ್ನ ತುಂಬಾ ಕೆಟ್ಟದಾಗಿದೆ",

    "ನನಗೆ ಈ ಉತ್ಪನ್ನ ಇಷ್ಟವಾಗಲಿಲ್ಲ",

    "ಈ ಉತ್ಪನ್ನದ ಗುಣಮಟ್ಟ ಕಳಪೆಯಾಗಿದೆ"
]


# ==========================================
# TESTING
# ==========================================

print("\n")
print("=" * 65)
print("COMBINED KANNADA SENTIMENT ANALYSIS")
print("=" * 65)


for sentence in test_sentences:

    result = analyzer.predict(sentence)

    print("\nInput:")
    print(sentence)

    print("\nRule-Based:")
    print(
        result["rule_based"]
    )

    print(
        "Rule Confidence:",
        f"{result['rule_confidence'] * 100:.2f}%"
    )

    print("\nML Prediction:")
    print(
        result["ml_prediction"]
    )

    print(
        "ML Confidence:",
        f"{result['ml_confidence'] * 100:.2f}%"
    )

    print("\nFinal Sentiment:")
    print(
        result["final_sentiment"]
    )

    print("\nReason:")
    print(
        result["reason"]
    )

    print("-" * 65)