from modules.sentiment import analyze_sentiment
from modules.improved_ml_sentiment import ImprovedMLSentimentAnalyzer


class CombinedSentimentAnalyzer:

    def __init__(self, dataset_path=None):

        self.ml_analyzer = ImprovedMLSentimentAnalyzer()

        self.ml_analyzer.load_model(
            "models/improved_ml_sentiment_model.pkl",
            "models/improved_tfidf_vectorizer.pkl"
        )

    def predict(self, text):

        # ==========================================
        # RULE-BASED ANALYSIS
        # ==========================================

        rule_result = analyze_sentiment(text)

        rule_sentiment = rule_result["sentiment"]
        rule_confidence = rule_result["confidence"]

        # ==========================================
        # IMPROVED ML ANALYSIS
        # ==========================================

        ml_prediction, ml_confidence = (
            self.ml_analyzer.predict(text)
        )

        # ==========================================
        # COMBINATION LOGIC
        # ==========================================

        # CASE 1:
        # Both models agree
        if rule_sentiment == ml_prediction:

            final_sentiment = rule_sentiment

            reason = (
                "Rule-Based and ML models agree."
            )

        # CASE 2:
        # Rule-Based model has very high confidence
        elif rule_confidence >= 0.90:

            final_sentiment = rule_sentiment

            reason = (
                "Rule-Based model has high confidence."
            )

        # CASE 3:
        # ML model has reasonably strong confidence
        elif ml_confidence >= 0.60:

            final_sentiment = ml_prediction

            reason = (
                "ML model has stronger confidence than the "
                "Rule-Based model."
            )

        # CASE 4:
        # Neither model is sufficiently confident
        else:

            final_sentiment = "uncertain"

            reason = (
                "Both models have low confidence."
            )

        # ==========================================
        # RETURN RESULT
        # ==========================================

        return {

            "rule_based": rule_sentiment,
            "rule_confidence": rule_confidence,

            "ml_prediction": ml_prediction,
            "ml_confidence": ml_confidence,

            "final_sentiment": final_sentiment,

            "reason": reason
        }
