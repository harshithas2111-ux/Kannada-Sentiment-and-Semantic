from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

from modules.combined_sentiment import CombinedSentimentAnalyzer
from modules.aspect_sentiment import AspectSentimentAnalyzer


# =========================================================
# FLASK APPLICATION
# =========================================================

app = Flask(__name__)
CORS(app)


# =========================================================
# EXISTING PROJECT PATH
# =========================================================

DATASET_PATH = "kannada_sentiment_dataset.csv"


# =========================================================
# LOAD EXISTING MODELS / MODULES
# =========================================================

print("\n========================================")
print("   Loading Kannada AI System")
print("========================================")

sentiment_analyzer = CombinedSentimentAnalyzer()

aspect_analyzer = AspectSentimentAnalyzer(
    DATASET_PATH
)

print("\nKannada AI System loaded successfully!")
print("========================================\n")


# =========================================================
# HOME ROUTE
# =========================================================

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# =========================================================
# ANALYZE KANNADA TEXT
# =========================================================

@app.route("/analyze", methods=["POST"])
def analyze():

    try:

        data = request.get_json()

        # Check input
        if not data or "text" not in data:

            return jsonify({
                "status": "error",
                "message": "Please provide text."
            }), 400


        text = data["text"].strip()


        if not text:

            return jsonify({
                "status": "error",
                "message": "Text cannot be empty."
            }), 400


        # -------------------------------------------------
        # EXISTING COMBINED SENTIMENT ANALYZER
        # -------------------------------------------------

        sentiment_result = sentiment_analyzer.predict(text)


        # -------------------------------------------------
        # EXISTING ASPECT SENTIMENT ANALYZER
        # -------------------------------------------------

        aspect_result = aspect_analyzer.analyze(text)


        # -------------------------------------------------
        # SEND RESULTS TO FRONTEND
        # -------------------------------------------------

        response = {

            "status": "success",

            "input": text,

            # Existing combined sentiment
            "sentiment": sentiment_result[
                "final_sentiment"
            ],

            "rule_based": sentiment_result[
                "rule_based"
            ],

            "rule_confidence": sentiment_result[
                "rule_confidence"
            ],

            "ml_prediction": sentiment_result[
                "ml_prediction"
            ],

            "ml_confidence": sentiment_result[
                "ml_confidence"
            ],

            "reason": sentiment_result[
                "reason"
            ],

            # Existing aspect analysis
            "aspects": aspect_result[
                "aspects"
            ],

            "aspect_overall_sentiment":
                aspect_result[
                    "overall_sentiment"
                ]
        }


        return jsonify(response)


    except Exception as e:

        print("\nERROR:", str(e))

        return jsonify({

            "status": "error",

            "message": str(e)

        }), 500


# =========================================================
# START SERVER
# =========================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )