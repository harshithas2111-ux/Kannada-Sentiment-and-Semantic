from modules.preprocessing import preprocess_text


# =========================================================
# KANNADA SENTIMENT ANALYSIS - RULE BASED MODEL
# =========================================================

# Positive Kannada and common code-mixed expressions
POSITIVE_WORDS = {
    "ಸಂತೋಷ",
    "ಸಂತೋಷವಾಗಿದೆ",
    "ಸಂತೋಷವಾಯಿತು",
    "ಖುಷಿ",
    "ಖುಷಿಯಾಗಿದೆ",
    "ಖುಷಿಯಾಯಿತು",
    "ಚೆನ್ನಾಗಿದೆ",
    "ಚೆನ್ನಾಯಿತು",
    "ಅದ್ಭುತ",
    "ಅದ್ಭುತವಾಗಿದೆ",
    "ಒಳ್ಳೆಯದು",
    "ಒಳ್ಳೆಯಾಗಿದೆ",
    "ಇಷ್ಟ",
    "ಇಷ್ಟವಾಯಿತು",
    "ಯಶಸ್ಸು",
    "ಯಶಸ್ವಿ",
    "ಗೆದ್ದೆ",
    "ಗೆದ್ದಿದ್ದೇನೆ",
    "ಅಭಿನಂದನೆ",
    "ಪ್ರೀತಿ",
    "ಸುಂದರ",
    "ಅತ್ಯುತ್ತಮ",
    "happy",
    "good",
    "great",
    "excellent",
    "awesome",
    "love",
    "best"
}


# Negative Kannada and common code-mixed expressions
NEGATIVE_WORDS = {
    "ದುಃಖ",
    "ದುಃಖವಾಗಿದೆ",
    "ದುಃಖವಾಯಿತು",
    "ಬೇಸರ",
    "ಬೇಸರವಾಗಿದೆ",
    "ಬೇಸರವಾಯಿತು",
    "ಕೆಟ್ಟ",
    "ಕೆಟ್ಟದಾಗಿದೆ",
    "ಕೋಪ",
    "ಕೋಪವಾಗಿದೆ",
    "ಇಷ್ಟವಿಲ್ಲ",
    "ಭಯ",
    "ಭಯವಾಗಿದೆ",
    "ನೋವು",
    "ನಿರಾಶೆ",
    "ನಿರಾಶೆಯಾಗಿದೆ",
    "ಫೇಲ್",
    "ವಿಫಲ",
    "ಸಮಸ್ಯೆ",
    "ತೊಂದರೆ",
    "worst",
    "bad",
    "sad",
    "angry",
    "hate",
    "problem",
    "fail",
    "failure",
    "disappointed",
    "disappointing"
}


# Words that can reverse or modify sentiment
NEGATION_WORDS = {
    "ಇಲ್ಲ",
    "ಅಲ್ಲ",
    "ವಿಲ್ಲ",
    "ಬೇಡ",
    "ಯಾವುದೂ",
    "not",
    "never",
    "no"
}


def analyze_sentiment(text):
    """
    Analyze the sentiment of Kannada / Kannada-English text.

    Returns:
        dictionary containing sentiment,
        confidence, scores and evidence.
    """

    # -----------------------------------------
    # PREPROCESS INPUT
    # -----------------------------------------

    result = preprocess_text(text)

    cleaned_text = result["cleaned_text"]
    tokens = result["tokens"]

    if not tokens:
        return {
            "sentiment": "Neutral",
            "confidence": 0.0,
            "positive_score": 0,
            "negative_score": 0,
            "positive_words": [],
            "negative_words": [],
            "negation_detected": False
        }

    # -----------------------------------------
    # FIND SENTIMENT WORDS
    # -----------------------------------------

    positive_matches = []
    negative_matches = []

    for token in tokens:

        if token in POSITIVE_WORDS:
            positive_matches.append(token)

        if token in NEGATIVE_WORDS:
            negative_matches.append(token)

    # -----------------------------------------
    # CALCULATE SCORES
    # -----------------------------------------

    positive_score = len(positive_matches)
    negative_score = len(negative_matches)

    # -----------------------------------------
    # CHECK NEGATION
    # -----------------------------------------

    negation_detected = any(
        token in NEGATION_WORDS
        for token in tokens
    )

    # -----------------------------------------
    # BASIC NEGATION HANDLING
    # -----------------------------------------

    if negation_detected:

        positive_score, negative_score = (
            negative_score,
            positive_score
        )

    # -----------------------------------------
    # FINAL SENTIMENT
    # -----------------------------------------

    total_score = positive_score + negative_score

    if total_score == 0:

        sentiment = "Neutral"
        confidence = 0.50

    elif positive_score > negative_score:

        sentiment = "Positive"

        confidence = (
            positive_score / total_score
        )

    elif negative_score > positive_score:

        sentiment = "Negative"

        confidence = (
            negative_score / total_score
        )

    else:

        sentiment = "Neutral"
        confidence = 0.50

    # -----------------------------------------
    # RETURN RESULT
    # -----------------------------------------

    return {
        "sentiment": sentiment,
        "confidence": round(confidence, 2),
        "positive_score": positive_score,
        "negative_score": negative_score,
        "positive_words": positive_matches,
        "negative_words": negative_matches,
        "negation_detected": negation_detected
    }