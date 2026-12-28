from modules.chatbot import generate_reply
from modules.chat_history import (
    initialize_database,
    create_conversation,
    save_message,
    list_conversations,
    get_messages,
    rename_conversation,
    delete_conversation,
    clear_conversations
)
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

from modules.combined_sentiment import CombinedSentimentAnalyzer
from modules.aspect_sentiment import AspectSentimentAnalyzer


# =========================================================
# FLASK APPLICATION
# =========================================================

app = Flask(__name__)
CORS(app)
initialize_database()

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
            "muril_prediction": sentiment_result[
                "muril_prediction"
            ],
            "muril_confidence": sentiment_result[
                "muril_confidence"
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

@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json()

        if not data or not data.get("message", "").strip():
            return jsonify({
                "status": "error",
                "message": "Please enter a message."
            }), 400

        user_message = data["message"].strip()
        conversation_id = data.get("conversation_id")

        # Create a new conversation if needed.
        if not conversation_id:
            conversation_id = create_conversation(
                title=user_message[:40]
            )
            previous_messages = []
        else:
            previous_messages = get_messages(conversation_id)

            if not any(
                chat["id"] == conversation_id
                for chat in list_conversations()
            ):
                return jsonify({
                    "status": "error",
                    "message": "Conversation not found."
                }), 404

        # Generate Kannada response.
        reply = generate_reply(previous_messages, user_message)

        # Save both messages.
        save_message(conversation_id, "user", user_message)
        save_message(conversation_id, "model", reply)

        return jsonify({
            "status": "success",
            "conversation_id": conversation_id,
            "reply": reply
        })

    except Exception as e:
        print("CHAT ERROR:", str(e))
        return jsonify({
            "status": "error",
            "message": "Unable to generate a response. Please try again."
        }), 500


@app.route("/chats", methods=["GET"])
def chats():
    return jsonify({
        "status": "success",
        "conversations": list_conversations()
    })


@app.route("/chats/<conversation_id>", methods=["GET"])
def chat_details(conversation_id):
    conversations = list_conversations()

    if not any(c["id"] == conversation_id for c in conversations):
        return jsonify({
            "status": "error",
            "message": "Conversation not found."
        }), 404

    return jsonify({
        "status": "success",
        "conversation_id": conversation_id,
        "messages": get_messages(conversation_id)
    })


@app.route("/chats/<conversation_id>", methods=["PATCH"])
def update_chat_title(conversation_id):
    data = request.get_json() or {}
    title = data.get("title", "").strip()

    if not title:
        return jsonify({
            "status": "error",
            "message": "Title cannot be empty."
        }), 400

    if not rename_conversation(conversation_id, title):
        return jsonify({
            "status": "error",
            "message": "Conversation not found."
        }), 404

    return jsonify({"status": "success"})


@app.route("/chats/<conversation_id>", methods=["DELETE"])
def remove_chat(conversation_id):
    if not delete_conversation(conversation_id):
        return jsonify({
            "status": "error",
            "message": "Conversation not found."
        }), 404

    return jsonify({"status": "success"})


@app.route("/chats", methods=["DELETE"])
def remove_all_chats():
    clear_conversations()
    return jsonify({"status": "success"})

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False 
    )