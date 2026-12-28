import os

from modules.ml_sentiment import MLSentimentAnalyzer


# Create models folder if it doesn't exist
os.makedirs("models", exist_ok=True)


# Create analyzer
analyzer = MLSentimentAnalyzer()


# Train model
analyzer.train(
    "kannada_sentiment_dataset.csv"
)


# Save model
analyzer.save_model(
    "models/ml_sentiment_model.pkl",
    "models/tfidf_vectorizer.pkl"
)