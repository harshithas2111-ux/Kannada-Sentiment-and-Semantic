import os

from modules.improved_ml_sentiment import (
    ImprovedMLSentimentAnalyzer
)


os.makedirs(
    "models",
    exist_ok=True
)


analyzer = ImprovedMLSentimentAnalyzer()


analyzer.train(
    "kannada_sentiment_dataset.csv"
)


analyzer.save_model(
    "models/improved_ml_sentiment_model.pkl",
    "models/improved_tfidf_vectorizer.pkl"
)