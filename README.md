# Kannada-Sentiment-and-Semantic
# Kannada Semantic and Sentiment Understanding System

An AI-powered Kannada language understanding system that combines rule-based techniques, traditional machine learning and transformer-based models to perform sentiment analysis, aspect-based sentiment analysis and Kannada conversational interactions.

## 1. Project Overview

Kannada is widely spoken across Karnataka, but many language-processing applications have limited support for understanding Kannada text, particularly informal expressions and Kannada-English mixed sentences.

The **Kannada Semantic and Sentiment Understanding System** aims to address this challenge by developing an AI-based platform that analyzes Kannada text, identifies sentiment, extracts aspect-level opinions and provides conversational responses in Kannada.

The system combines traditional NLP techniques with modern transformer-based deep learning models to improve sentiment classification and contextual understanding.

## 2. Key Features

- Kannada sentiment analysis.
- Support for Kannada and Kannada-English mixed text.
- Rule-based sentiment classification.
- Machine learning-based sentiment classification.
- Fine-tuned MuRIL transformer-based sentiment classification.
- Confidence-based combined sentiment prediction.
- Aspect-based sentiment analysis.
- Semantic analysis using sentence embeddings and cosine similarity.
- Explainable sentiment predictions with supporting information.
- Kannada conversational chatbot.
- Conversation history management.
- Web-based interface using Flask.

## 3. System Architecture

The system consists of the following major components:

1. **User Input:** Accepts Kannada or Kannada-English text.
2. **Text Preprocessing:** Performs text cleaning, Unicode normalization, noise removal and tokenization.
3. **Feature Extraction:** Extracts word-level and character-level TF-IDF features.
4. **Rule-Based Analysis:** Identifies sentiment using predefined positive, negative and negation terms.
5. **Machine Learning Analysis:** Uses Logistic Regression with TF-IDF features.
6. **Transformer-Based Analysis:** Uses a fine-tuned MuRIL model for contextual sentiment classification.
7. **Combined Sentiment Engine:** Combines model predictions using confidence-based decision logic.
8. **Aspect-Based Analysis:** Identifies configured Kannada aspect terms and their associated sentiment.
9. **Semantic Analysis:** Uses sentence embeddings and cosine similarity for semantic comparison.
10. **Conversational Interface:** Provides Kannada responses through an AI-powered chatbot.

## 4. Models and Techniques

### A. Rule-Based Sentiment Analysis

Uses predefined Kannada and English positive and negative sentiment dictionaries.

Techniques:
- Lexicon-based sentiment analysis.
- Negation handling.
- Sentiment scoring.

### B. TF-IDF + Logistic Regression

A traditional machine learning approach for sentiment classification.

Techniques:
- Word-level TF-IDF.
- Character-level TF-IDF.
- N-gram feature extraction.
- Logistic Regression.
- Probability-based confidence estimation.

### C. MuRIL-Based Sentiment Analysis

The system incorporates a fine-tuned version of Google's MuRIL model.

**Base model:** `google/muril-base-cased`

MuRIL is a multilingual transformer model developed with a focus on Indian languages.

Implementation:
- Fine-tuning using a labelled Kannada sentiment dataset.
- Binary sentiment classification.
- Positive and Negative sentiment prediction.
- Softmax-based confidence estimation.
- Local inference using PyTorch and Hugging Face Transformers.

### D. Combined Sentiment Engine

The combined engine integrates:
- Rule-Based Sentiment Analysis.
- TF-IDF + Logistic Regression.
- Fine-tuned MuRIL.

It uses confidence-based decision rules to determine the final sentiment while retaining individual model predictions for comparison.

### E. Aspect-Based Sentiment Analysis

Identifies configured aspects in Kannada text and analyzes their associated sentiment.

The system includes Kannada aspect terms and aspect-level sentiment analysis.

### F. Semantic Analysis

Uses sentence embeddings and cosine similarity to compare the semantic meaning of text.

### G. Kannada Conversational Chatbot

Provides conversational responses in Kannada through a Gemini-powered chatbot integration.

The chatbot also supports conversation creation, history retrieval, renaming and deletion.

## 5. Model Evaluation

The fine-tuned MuRIL model was compared with a TF-IDF + Logistic Regression baseline using an independent held-out test dataset.

| Model | Accuracy |
|---|---:|
| TF-IDF + Logistic Regression | 82.54% |
| Fine-tuned MuRIL | 84.41% |

**Key observations:**
- MuRIL achieved approximately 1.87 percentage points higher accuracy than the TF-IDF baseline.
- MuRIL correctly classified 406 out of 481 test samples.
- TF-IDF correctly classified 397 out of 481 test samples.
- MuRIL showed an improvement in contextual Kannada sentiment classification on the evaluated dataset.

Note: The evaluation used a held-out split from the same dataset source, rather than a completely external dataset. These results apply to binary Positive/Negative classification.

## 6. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Transformer Models | Hugging Face Transformers, MuRIL |
| NLP Techniques | TF-IDF, Tokenization, Sentence Embeddings |
| Similarity Measurement | Cosine Similarity |
| Conversational AI | Gemini API |
| Data Processing | Pandas, NumPy |
| Version Control | Git and GitHub |

## 7. Project Directory Structure

```text
Kannada_sentiment_Syntax/
│
├── app.py
│
├── modules/
│   ├── preprocessing.py
│   ├── sentiment.py
│   ├── ml_sentiment.py
│   ├── improved_ml_sentiment.py
│   ├── muril_sentiment.py
│   ├── combined_sentiment.py
│   ├── aspect_analysis.py
│   ├── aspect_sentiment.py
│   ├── semantic_analysis.py
│   ├── chatbot.py
│   ├── chat_history.py
│   ├── intent.py
│   ├── response.py
│   ├── explainability.py
│   ├── transformer_dataset.py
│   ├── transformer_model.py
│   ├── transformer_trainer.py
│   └── transformer_evaluator.py
│
├── models/
│   ├── improved_ml_sentiment_model.pkl
│   ├── improved_tfidf_vectorizer.pkl
│   └── muril_flask_model/
│
├── data/
│
├── evaluation/
│
├── notebook/
     |-MURIL_model.ipynb
│
├── scripts/
│
├── static/
│   ├── style.css
│   └── script.js
│
├── templates/
│   └── index.html
│
├── tests/
│
├── requirements.txt
├── .gitignore
├── README.md
└── .env
```

Note: The directory structure represents the main project organization. Some directories may contain additional files or experiments.

## 8. Installation and Setup

### Prerequisites

- Python 3.11 or a compatible Python environment.
- Git.
- VS Code or another Python IDE.
- Internet connection for initial dependency installation and Gemini API access.

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project directory:

```bash
cd Kannada_sentiment_Syntax
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Model Files

Place the trained model files in their respective directories.

Required TF-IDF model files:

- `models/improved_ml_sentiment_model.pkl`
- `models/improved_tfidf_vectorizer.pkl`

Required MuRIL model files:

- `models/muril_flask_model/config.json`
- `models/muril_flask_model/model.safetensors`
- `models/muril_flask_model/tokenizer.json`
- `models/muril_flask_model/tokenizer_config.json`

The large MuRIL model weights are not included in the Git repository. They must be obtained separately and placed in the specified directory.

### Step 5: Configure API Credentials

Create a `.env` file in the project root and configure the Gemini API key using the environment variable expected by `modules/chatbot.py`.

Do not upload API keys or other credentials to GitHub.

### Step 6: Run the Application

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5000
```

## 9. API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Loads the web application |
| `/analyze` | POST | Performs sentiment and aspect analysis |
| `/chat` | POST | Generates Kannada chatbot responses |
| `/chats` | GET | Retrieves conversation history |
| `/chats` | DELETE | Clears conversation history |
| `/chats/<conversation_id>` | GET | Retrieves a conversation |
| `/chats/<conversation_id>` | PATCH | Renames a conversation |
| `/chats/<conversation_id>` | DELETE | Deletes a conversation |

### Example Sentiment API Request

```json
{
  "text": "ಈ ಸಿನಿಮಾ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ."
}
```

### Example API Response

```json
{
  "status": "success",
  "input": "ಈ ಸಿನಿಮಾ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ.",
  "sentiment": "Positive",
  "rule_based": "Positive",
  "rule_confidence": 1.0,
  "ml_prediction": "Negative",
  "ml_confidence": 0.5166,
  "muril_prediction": "Positive",
  "muril_confidence": 0.8674,
  "reason": "Rule-Based model has high confidence."
}
```

The example shows the sentiment predictions returned by the different models. Confidence values can vary between inputs.

## 10. Current Limitations

- MuRIL currently supports binary Positive/Negative classification and does not independently classify Neutral or Mixed sentiment.
- Aspect detection depends on configured aspect terms and may not recognize every aspect or sentence.
- Kannada-English mixed-language text may require additional preprocessing and training data.
- Confidence scores do not guarantee prediction correctness.
- Semantic understanding and conversational response generation are separate components of the application.

## 11. Future Enhancements

- Improve sentiment classification for Kannada-English mixed text.
- Extend sentiment classification to Neutral and Mixed categories.
- Expand the Kannada aspect vocabulary.
- Improve aspect-level sentiment detection.
- Enhance semantic understanding of context-dependent expressions.
- Add more Kannada training data from different domains.
- Improve explainability with supporting words and evidence.
- Expand offline Kannada language-processing capabilities.

## 12. Project Objective

The overall objective is to develop an integrated Kannada language understanding platform that combines NLP, machine learning and transformer-based approaches to make Kannada text analysis and conversational interaction more accessible.

---

**Project:** Kannada Semantic and Sentiment Understanding System
