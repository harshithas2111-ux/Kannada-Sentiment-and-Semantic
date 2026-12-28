from modules.semantic_analysis import KannadaSemanticAnalyzer


analyzer = KannadaSemanticAnalyzer()


test_pairs = [

    (
        "ಈ ಮೊಬೈಲ್‌ನ ಕ್ಯಾಮೆರಾ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ",
        "ಈ ಫೋನ್‌ನ ಕ್ಯಾಮೆರಾ ಉತ್ತಮವಾಗಿದೆ"
    ),

    (
        "ಈ ಉತ್ಪನ್ನ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ",
        "ಈ ಉತ್ಪನ್ನ ಅದ್ಭುತವಾಗಿದೆ"
    ),

    (
        "ಈ ಮೊಬೈಲ್‌ನ ಬ್ಯಾಟರಿ ಬೇಗ ಖಾಲಿಯಾಗುತ್ತದೆ",
        "ಈ ಫೋನ್‌ನ ಬ್ಯಾಟರಿ ಬಹಳ ಕೆಟ್ಟದಾಗಿದೆ"
    ),

    (
        "ಈ ಉತ್ಪನ್ನ ಉತ್ತಮವಾಗಿದೆ",
        "ನಾನು ಇಂದು ಕಾಲೇಜಿಗೆ ಹೋಗುತ್ತೇನೆ"
    )
]


print("\n")
print("=" * 65)
print("KANNADA SEMANTIC ANALYSIS")
print("=" * 65)


for text1, text2 in test_pairs:

    result = analyzer.compare_sentences(
        text1,
        text2
    )

    print("\nSentence 1:")
    print(result["sentence_1"])

    print("\nSentence 2:")
    print(result["sentence_2"])

    print(
        "\nSemantic Similarity:",
        f"{result['similarity_score'] * 100:.2f}%"
    )

    print(
        "Meaning:",
        result["meaning"]
    )

    print("-" * 65)