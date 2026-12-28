
from modules.sentiment import analyze_sentiment
from modules.improved_ml_sentiment import ImprovedMLSentimentAnalyzer
from modules.muril_sentiment import MuRILSentimentAnalyzer


class CombinedSentimentAnalyzer:

    def __init__(self, dataset_path=None):

        # Existing TF-IDF model
        self.ml_analyzer = ImprovedMLSentimentAnalyzer()

        self.ml_analyzer.load_model(
            "models/improved_ml_sentiment_model.pkl",
            "models/improved_tfidf_vectorizer.pkl"
        )

        # Fine-tuned MuRIL model
        self.muril_analyzer = MuRILSentimentAnalyzer(
            "models/muril_flask_model"
        )

    def predict(self, text):

        # RULE-BASED ANALYSIS
        rule_result = analyze_sentiment(text)

        rule_sentiment = rule_result["sentiment"]
        rule_confidence = rule_result["confidence"]

        # TF-IDF MODEL
        ml_prediction, ml_confidence = (
            self.ml_analyzer.predict(text)
        )

        # MuRIL MODEL
        muril_prediction, muril_confidence = (
            self.muril_analyzer.predict(text)
        )

        # FINAL SENTIMENT DECISION

        if rule_sentiment == "Neutral":

            final_sentiment = "Neutral"
            reason = "No clear sentiment detected by the rule-based model."

        elif rule_confidence >= 0.90:

            final_sentiment = rule_sentiment
            reason = "Rule-Based model has high confidence."

        elif muril_confidence >= 0.60:

            final_sentiment = muril_prediction
            reason = "MuRIL model provides the primary sentiment prediction."

        elif ml_confidence >= 0.60:

            final_sentiment = ml_prediction
            reason = "TF-IDF model provides the prediction because MuRIL confidence is low."

        else:

            final_sentiment = "uncertain"
            reason = "All models have insufficient confidence."

        return {

            "rule_based": rule_sentiment,
            "rule_confidence": rule_confidence,

            "ml_prediction": ml_prediction,
            "ml_confidence": ml_confidence,

            "muril_prediction": muril_prediction,
            "muril_confidence": muril_confidence,

            "final_sentiment": final_sentiment,
            "reason": reason
        }
