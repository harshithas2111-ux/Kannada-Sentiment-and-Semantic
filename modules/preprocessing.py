
import re
import unicodedata


# -----------------------------------------
# KANNADA TEXT PREPROCESSING MODULE
# -----------------------------------------


def normalize_unicode(text):
    """
    Normalize Unicode characters.
    This helps maintain consistent Kannada text.
    """
    return unicodedata.normalize("NFC", text)


def remove_urls(text):
    """
    Remove URLs from the input.
    """
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    return text


def remove_html(text):
    """
    Remove HTML tags.
    """
    text = re.sub(r"<.*?>", " ", text)
    return text


def clean_text(text):
    """
    Main preprocessing function.
    Supports Kannada, English and code-mixed text.
    """

    if not isinstance(text, str):
        return ""

    # 1. Normalize Unicode
    text = normalize_unicode(text)

    # 2. Convert English characters to lowercase
    text = text.lower()

    # 3. Remove URLs
    text = remove_urls(text)

    # 4. Remove HTML tags
    text = remove_html(text)

    # 5. Preserve Kannada Unicode, English letters,
    #    digits, whitespace and emojis.
    text = re.sub(
        r"[^\u0C80-\u0CFFa-zA-Z0-9\s\U0001F300-\U0001FAFF]",
        " ",
        text
    )

    # 6. Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    # 7. Remove leading and trailing spaces
    text = text.strip()

    return text


# -----------------------------------------
# TOKENIZATION
# -----------------------------------------

def tokenize_text(text):
    """
    Basic whitespace tokenization.
    """

    cleaned_text = clean_text(text)

    if not cleaned_text:
        return []

    return cleaned_text.split()


# -----------------------------------------
# PREPROCESSING PIPELINE
# -----------------------------------------

def preprocess_text(text):
    """
    Returns cleaned text and tokens.
    """

    cleaned = clean_text(text)

    tokens = tokenize_text(cleaned)

    return {
        "original_text": text,
        "cleaned_text": cleaned,
        "tokens": tokens,
        "token_count": len(tokens)
    }