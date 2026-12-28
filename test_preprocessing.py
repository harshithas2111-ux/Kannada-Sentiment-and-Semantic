
from modules.preprocessing import preprocess_text


test_sentences = [
    "ನನಗೆ ತುಂಬಾ ಸಂತೋಷವಾಗಿದೆ!!! 😊",

    "ನನಗೆ ಈ ಸಿನಿಮಾ ಇಷ್ಟವಿಲ್ಲ.",

    "Nange ivattu tumba happy agide",

    "ನಾನು today ತುಂಬಾ happy ಆಗಿದ್ದೇನೆ",

    "ನಮಸ್ಕಾರ    ಹೇಗಿದ್ದೀರಿ???",

    "ನನಗೆ ಸಹಾಯ ಬೇಕು https://example.com"
]


for sentence in test_sentences:

    result = preprocess_text(sentence)

    print("\nOriginal:", result["original_text"])

    print("Cleaned:", result["cleaned_text"])

    print("Tokens:", result["tokens"])

    print("Token Count:", result["token_count"])

    print("-" * 50)