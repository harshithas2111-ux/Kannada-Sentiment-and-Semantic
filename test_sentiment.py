from modules.sentiment import analyze_sentiment


# =========================================================
# SENTIMENT TEST CASES
# =========================================================

test_sentences = [

    # Positive Kannada
    "ನನಗೆ ತುಂಬಾ ಸಂತೋಷವಾಗಿದೆ",

    "ಈ ಸಿನಿಮಾ ನನಗೆ ತುಂಬಾ ಇಷ್ಟವಾಯಿತು",

    "ಇದು ಅದ್ಭುತವಾಗಿದೆ",

    "ನಾನು ಪರೀಕ್ಷೆಯಲ್ಲಿ ಗೆದ್ದೆ",

    # Negative Kannada
    "ನನಗೆ ತುಂಬಾ ಬೇಸರವಾಗಿದೆ",

    "ಈ ಸಿನಿಮಾ ನನಗೆ ಇಷ್ಟವಿಲ್ಲ",

    "ನನಗೆ ತುಂಬಾ ಕೋಪವಾಗಿದೆ",

    "ನಾನು ಪರೀಕ್ಷೆಯಲ್ಲಿ ಫೇಲ್ ಆಗಿದ್ದೇನೆ",

    # Neutral Kannada
    "ನನ್ನ ಹೆಸರು ರವಿ",

    "ನಾನು ಬೆಂಗಳೂರಿನಲ್ಲಿ ವಾಸಿಸುತ್ತೇನೆ",

    "ಇಂದು ಸೋಮವಾರ",

    # Code-mixed Kannada
    "Nange tumba happy agide",

    "This movie is good",

    "ನಾನು ತುಂಬಾ happy ಆಗಿದ್ದೇನೆ",

    "ನನಗೆ ಈ movie ಇಷ್ಟವಿಲ್ಲ"
]


# =========================================================
# RUN TESTS
# =========================================================

for sentence in test_sentences:

    result = analyze_sentiment(sentence)

    print("\n----------------------------------------")

    print("Input:", sentence)

    print("Sentiment:", result["sentiment"])

    print(
        "Confidence:",
        result["confidence"] * 100,
        "%"
    )

    print(
        "Positive Score:",
        result["positive_score"]
    )

    print(
        "Negative Score:",
        result["negative_score"]
    )

    print(
        "Positive Evidence:",
        result["positive_words"]
    )

    print(
        "Negative Evidence:",
        result["negative_words"]
    )

    print(
        "Negation Detected:",
        result["negation_detected"]
    )