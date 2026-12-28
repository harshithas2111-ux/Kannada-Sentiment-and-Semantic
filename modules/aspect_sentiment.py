import re

from modules.aspect_analysis import AspectAnalyzer
from modules.combined_sentiment import CombinedSentimentAnalyzer


class AspectSentimentAnalyzer:
    """
    Aspect-Level Sentiment Analysis

    Detects Kannada aspects and determines the sentiment
    associated with each aspect using:
    1. Local context
    2. Kannada sentiment cues
    3. Existing ML model
    """

    def __init__(self, dataset_path):

        self.dataset_path = dataset_path

        # Existing aspect detector
        self.aspect_analyzer = AspectAnalyzer(dataset_path)

        # Existing sentiment analyzer
        self.sentiment_analyzer = CombinedSentimentAnalyzer(
            dataset_path
        )

        # Strong Kannada positive expressions
        self.positive_words = [
            "ಚೆನ್ನಾಗಿದೆ",
            "ಚೆನ್ನಾಗಿತ್ತು",
            "ಉತ್ತಮವಾಗಿದೆ",
            "ಉತ್ತಮ",
            "ಅದ್ಭುತವಾಗಿದೆ",
            "ಅದ್ಭುತ",
            "ಸುಂದರವಾಗಿದೆ",
            "ಸುಂದರ",
            "ಅದ್ಭುತ",
            "ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ",
            "ತುಂಬಾ ಉತ್ತಮವಾಗಿದೆ",
            "ಇಷ್ಟವಾಯಿತು",
            "ಇಷ್ಟವಾಗಿದೆ",
            "ಒಳ್ಳೆಯದು",
            "ಒಳ್ಳೆಯಾಗಿದೆ",
            "ಉತ್ತಮವಾಗಿ",
            "ಚೆನ್ನಾಗಿ"
        ]

        # Strong Kannada negative expressions
        self.negative_words = [
            "ಕೆಟ್ಟದಾಗಿದೆ",
            "ಕೆಟ್ಟಿದೆ",
            "ಕೆಟ್ಟ",
            "ಕಳಪೆಯಾಗಿದೆ",
            "ಕಳಪೆ",
            "ಹೆಚ್ಚಾಗಿದೆ",
            "ಹೆಚ್ಚು",
            "ಸರಿಯಾಗಿ ಕೆಲಸ ಮಾಡುತ್ತಿಲ್ಲ",
            "ಕೆಲಸ ಮಾಡುತ್ತಿಲ್ಲ",
            "ಇಷ್ಟವಾಗಲಿಲ್ಲ",
            "ಇಷ್ಟವಿಲ್ಲ",
            "ತೊಂದರೆಯಾಗಿದೆ",
            "ತೊಂದರೆ",
            "ಬೇಗ ಖಾಲಿಯಾಗುತ್ತದೆ",
            "ಖಾಲಿಯಾಗುತ್ತದೆ",
            "ಕಡಿಮೆಯಾಗಿದೆ",
            "ಕಡಿಮೆ",
            "ನಿಧಾನವಾಗಿದೆ",
            "ನಿಧಾನ",
            "ಸಮಸ್ಯೆಯಾಗಿದೆ",
            "ಸಮಸ್ಯೆ"
        ]

        # Words that usually indicate contrast
        self.contrast_words = [
            "ಆದರೆ",
            "ಆದ್ರೆ",
            "ಆದರೂ",
            "ಆದ್ರೂ"
        ]

    def _clean_text(self, text):

        if not isinstance(text, str):
            return ""

        text = text.strip()
        text = re.sub(r"\s+", " ", text)

        return text

    def _split_into_contexts(self, text):

        # Contrast words create strong sentiment boundaries.
        pattern = (
    r"\s+(?:ಆದರೆ|ಆದ್ರೆ|ಆದರೂ|ಆದ್ರೂ|ಮತ್ತು|ಹಾಗೂ)\s+"
)

        parts = re.split(pattern, text)

        parts = [
            part.strip()
            for part in parts
            if part.strip()
        ]

        return parts

    def _find_context_for_aspect(self, text, aspect):
        contexts = self._split_into_contexts(text)

        # First: find the context containing the actual aspect term.
        for context in contexts:
            if self._contains_term(context, aspect):
                return context

        # Related-aspect context handling.
        related_aspects = {
        "Food Quality": [
            "ರುಚಿ",
            "ರುಚಿಯಾದ",
            "ಆಹಾರ",
            "ಊಟ",
            "ತಿಂಡಿ"
        ],

        "Camera": [
            "ಫೋಟೋ",
            "ಲೆನ್ಸ್"
        ],

        "Sound Quality": [
            "ಧ್ವನಿ",
            "ಆಡಿಯೋ",
            "ಸ್ಪೀಕರ್"
        ],

        "Connectivity": [
            "ಬ್ಲೂಟೂತ್",
            "ವೈಫೈ",
            "ವೈ-ಫೈ",
            "ಕನೆಕ್ಷನ್"
        ]
    }

        related_terms = related_aspects.get(aspect, [])

        for context in contexts:
            for term in related_terms:
                if self._contains_term(context, term):
                    return context

        return text

    def _contains_term(self, text, term):

        """
        Safer term matching.

        Prevents short terms from matching as part
        of unrelated words.
        """

        pattern = rf"(?<!\S){re.escape(term)}(?!\S)"

        return re.search(pattern, text) is not None

    def _detect_rule_sentiment(self, context):

        """
        Detect strong sentiment expressions in local context.
        """

        positive_matches = []
        negative_matches = []

        for word in self.positive_words:

            if word in context:
                positive_matches.append(word)

        for word in self.negative_words:

            if word in context:
                negative_matches.append(word)

        # Negative takes priority if both appear.
        if negative_matches and not positive_matches:

            return {
                "sentiment": "Negative",
                "confidence": 0.95,
                "matched_words": negative_matches
            }

        if positive_matches and not negative_matches:

            return {
                "sentiment": "Positive",
                "confidence": 0.95,
                "matched_words": positive_matches
            }

        if positive_matches and negative_matches:

            return {
                "sentiment": "Uncertain",
                "confidence": 0.50,
                "matched_words": (
                    positive_matches +
                    negative_matches
                )
            }

        return {
            "sentiment": "Uncertain",
            "confidence": 0.0,
            "matched_words": []
        }

    def _get_ml_sentiment(self, context):

        result = self.sentiment_analyzer.predict(context)

        sentiment = result.get(
            "final_sentiment",
            "uncertain"
        )

        rule_confidence = float(
            result.get("rule_confidence", 0.0)
        )

        ml_confidence = float(
            result.get("ml_confidence", 0.0)
        )

        if sentiment:

            sentiment = str(sentiment).lower()

        if sentiment == "positive":
            normalized = "Positive"

        elif sentiment == "negative":
            normalized = "Negative"

        elif sentiment == "neutral":
            normalized = "Neutral"

        else:
            normalized = "Uncertain"

        return {
            "sentiment": normalized,
            "rule_confidence": rule_confidence,
            "ml_confidence": ml_confidence
        }

    def _determine_sentiment(self, context):

    # First check strong local Kannada sentiment cues.
        rule_result = self._detect_rule_sentiment(context)

        if rule_result["sentiment"] in ["Positive", "Negative"]:

            return {
                "sentiment": rule_result["sentiment"],
                "confidence": rule_result["confidence"],
                "method": "Kannada sentiment cue",
                "matched_words": rule_result["matched_words"]
            }

    # Otherwise use the existing ML model.
        ml_result = self._get_ml_sentiment(context)

        ml_sentiment = ml_result["sentiment"]
        confidence = ml_result["ml_confidence"]

        if ml_sentiment in ["Positive", "Negative"]:

            return {
                "sentiment": ml_sentiment,
                "confidence": confidence,
                "method": "Combined ML model",
                "matched_words": []
            }

    # If neither rule-based nor ML prediction is reliable.
        return {
        "sentiment": "Uncertain",
        "confidence": max(
            rule_result["confidence"],
            confidence
        ),
        "method": "Insufficient evidence",
        "matched_words": []
    }

    def analyze(self, text):

        text = self._clean_text(text)

        # Detect normalized aspects
        aspect_result = self.aspect_analyzer.analyze(text)

        detected_aspects = aspect_result["aspects"]

        results = []

        for aspect in detected_aspects:

            kannada_term = aspect["kannada_term"]
            normalized_aspect = aspect["aspect"]

            context = self._find_context_for_aspect(
                text,
                kannada_term
            )

            sentiment_result = self._determine_sentiment(
                context
            )

            results.append({
                "kannada_term": kannada_term,
                "aspect": normalized_aspect,
                "context": context,
                "sentiment": sentiment_result["sentiment"],
                "confidence": sentiment_result["confidence"],
                "method": sentiment_result["method"],
                "matched_words": sentiment_result["matched_words"]
            })

        overall_sentiment = self._calculate_overall_sentiment(
            results
        )

        return {
            "input": text,
            "aspects": results,
            "overall_sentiment": overall_sentiment
        }

    def _calculate_overall_sentiment(self, results):

        sentiments = [
            item["sentiment"]
            for item in results
        ]

        positive_exists = "Positive" in sentiments
        negative_exists = "Negative" in sentiments

        if positive_exists and negative_exists:
            return "Mixed"

        if positive_exists:
            return "Positive"

        if negative_exists:
            return "Negative"

        return "Uncertain"

    def print_analysis(self, text):

        result = self.analyze(text)

        print("\n" + "=" * 70)
        print("ASPECT-LEVEL SENTIMENT ANALYSIS")
        print("=" * 70)

        print("\nInput:")
        print(result["input"])

        print("\nAspect Sentiments:")

        if not result["aspects"]:

            print(" - No aspects detected.")

        else:

            for item in result["aspects"]:

                print(
                    f"\n - Aspect: {item['aspect']}"
                )

                print(
                    f"   Kannada term: "
                    f"{item['kannada_term']}"
                )

                print(
                    f"   Context: "
                    f"{item['context']}"
                )

                print(
                    f"   Sentiment: "
                    f"{item['sentiment']}"
                )

                print(
                    f"   Confidence: "
                    f"{item['confidence'] * 100:.2f}%"
                )

                print(
                    f"   Method: "
                    f"{item['method']}"
                )

                if item["matched_words"]:

                    print(
                        f"   Evidence: "
                        f"{', '.join(item['matched_words'])}"
                    )

        print(
            f"\nOverall Sentiment: "
            f"{result['overall_sentiment']}"
        )

        print("=" * 70)