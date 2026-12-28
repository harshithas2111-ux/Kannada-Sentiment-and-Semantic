from modules.aspect_sentiment import AspectSentimentAnalyzer


DATASET_PATH = "kannada_sentiment_dataset.csv"


def main():

    analyzer = AspectSentimentAnalyzer(DATASET_PATH)

    test_sentences = [

        # 1. Single positive aspect
        "ಈ ಉತ್ಪನ್ನದ ಬೆಲೆ ತುಂಬಾ ಉತ್ತಮವಾಗಿದೆ.",

        # 2. Single negative aspect
        "ಈ ಉತ್ಪನ್ನದ ಬೆಲೆ ತುಂಬಾ ಹೆಚ್ಚಾಗಿದೆ.",

        # 3. Two positive aspects
        "ಈ ಮೊಬೈಲ್‌ನ ಕ್ಯಾಮೆರಾ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ ಮತ್ತು ಬ್ಯಾಟರಿ ಉತ್ತಮವಾಗಿದೆ.",

        # 4. Mixed sentiment
        "ಈ ಮೊಬೈಲ್‌ನ ಕ್ಯಾಮೆರಾ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ ಆದರೆ ಬ್ಯಾಟರಿ ಬೇಗ ಖಾಲಿಯಾಗುತ್ತದೆ.",

        # 5. Negative connectivity
        "ಬ್ಲೂಟೂತ್ ಸಂಪರ್ಕ ಸರಿಯಾಗಿ ಕೆಲಸ ಮಾಡುತ್ತಿಲ್ಲ.",

        # 6. Two positive aspects
        "ಈ ಹೋಟೆಲ್ ತುಂಬಾ ಸ್ವಚ್ಛವಾಗಿದೆ ಮತ್ತು ವೈಫೈ ಉತ್ತಮವಾಗಿದೆ.",

        # 7. Movie aspects
        "ಚಿತ್ರದ ಕಥೆ ಮತ್ತು ನಟನೆ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ.",

        # 8. Mixed food sentiment
        "ಆಹಾರದ ರುಚಿ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ ಆದರೆ ಬೆಲೆ ತುಂಬಾ ಹೆಚ್ಚಾಗಿದೆ."
    ]

    for sentence in test_sentences:

        analyzer.print_analysis(sentence)


if __name__ == "__main__":
    main()