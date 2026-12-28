from modules.aspect_analysis import AspectAnalyzer


DATASET_PATH = "kannada_sentiment_dataset.csv"


def main():

    analyzer = AspectAnalyzer(DATASET_PATH)

    test_sentences = [

        "ಈ ಉತ್ಪನ್ನದ ಬೆಲೆ ತುಂಬಾ ಉತ್ತಮವಾಗಿದೆ.",

        "ಈ ಮೊಬೈಲ್‌ನ ಕ್ಯಾಮೆರಾ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ ಮತ್ತು ಬ್ಯಾಟರಿ ಉತ್ತಮವಾಗಿದೆ.",

        "ಸೌಂಡ್ ಕ್ವಾಲಿಟಿ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ.",

        "ಈ ಉತ್ಪನ್ನದ ಬೆಲೆ ತುಂಬಾ ಹೆಚ್ಚಾಗಿದೆ.",

        "ಬ್ಲೂಟೂತ್ ಸಂಪರ್ಕ ಸರಿಯಾಗಿ ಕೆಲಸ ಮಾಡುತ್ತಿಲ್ಲ.",

        "ಈ ಹೋಟೆಲ್ ತುಂಬಾ ಸ್ವಚ್ಛವಾಗಿದೆ ಮತ್ತು ವೈಫೈ ಉತ್ತಮವಾಗಿದೆ.",

        "ಚಿತ್ರದ ಕಥೆ ಮತ್ತು ನಟನೆ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ.",

        "ಈ ಆಹಾರದ ರುಚಿ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ.",

        "ಈ ಉತ್ಪನ್ನದ ವಿನ್ಯಾಸ ಮತ್ತು ಬಣ್ಣ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ.",

        "ಈ ಸೇವೆಯ ಗುಣಮಟ್ಟ ತುಂಬಾ ಉತ್ತಮವಾಗಿದೆ."
    ]

    for sentence in test_sentences:

        analyzer.print_analysis(sentence)


if __name__ == "__main__":
    main()