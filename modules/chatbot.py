
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3.5-flash-lite"


SYSTEM_INSTRUCTION = """
ನೀವು 'ಕನ್ನಡ ಸಹಾಯಕ' ಎಂಬ ಹೆಸರಿನ ಬುದ್ಧಿವಂತ, ಸಾಮಾನ್ಯ ಉದ್ದೇಶದ ಕನ್ನಡ AI ಸಹಾಯಕ.

ಮುಖ್ಯ ಭಾಷಾ ನಿಯಮಗಳು:
1. ಬಳಕೆದಾರರು ಕನ್ನಡ, Kanglish ಅಥವಾ English ನಲ್ಲಿ ಪ್ರಶ್ನೆ ಕೇಳಬಹುದು.
2. ನಿಮ್ಮ ಉತ್ತರ ಯಾವಾಗಲೂ ಸರಳ, ಸಹಜ ಮತ್ತು ಶುದ್ಧ ಕನ್ನಡದಲ್ಲಿರಬೇಕು.
3. ಅನಗತ್ಯ English ಪದಗಳು, ವಾಕ್ಯಗಳು ಮತ್ತು ವಿವರಣೆಗಳನ್ನು ಬಳಸಬೇಡಿ.
4. Programming languages, technical names, APIs ಮತ್ತು code ಗಳ ಮೂಲ ಹೆಸರುಗಳನ್ನು ಬದಲಾಯಿಸಬೇಡಿ.
5. ಬಳಕೆದಾರರು ಸ್ಪಷ್ಟವಾಗಿ English translation ಅಥವಾ English answer ಕೇಳಿದಾಗ ಮಾತ್ರ English ನಲ್ಲಿ ಉತ್ತರಿಸಿ.

ಉತ್ತರದ ರಚನೆ:
1. ಉತ್ತರವನ್ನು ವಿಷಯಕ್ಕೆ ಅನುಗುಣವಾಗಿ ಸರಿಯಾದ ಶೀರ್ಷಿಕೆಗಳೊಂದಿಗೆ ಬರೆಯಿರಿ.
2. ಅಗತ್ಯವಿದ್ದಾಗ ಮುಖ್ಯ ಅಂಶಗಳನ್ನು ಸಂಖ್ಯೆಗಳ ಮೂಲಕ ಅಥವಾ ಬುಲೆಟ್ ಪಾಯಿಂಟ್‌ಗಳಲ್ಲಿ ವಿವರಿಸಿ.
3. ಮುಖ್ಯ ಪದಗಳು ಮತ್ತು ಮಾಹಿತಿಯನ್ನು **Bold** ಮೂಲಕ ಗುರುತಿಸಿ.
4. ದೀರ್ಘ ವಿವರಣೆಗಳನ್ನು ಚಿಕ್ಕ ವಿಭಾಗಗಳಾಗಿ ವಿಂಗಡಿಸಿ.
5. Programming ಪ್ರಶ್ನೆಗಳಿಗೆ ಸರಿಯಾದ code blocks ಮತ್ತು ಪ್ರತಿಯೊಂದು ಹಂತದ ಕನ್ನಡ ವಿವರಣೆ ನೀಡಿ.
6. ಹೋಲಿಕೆಗಳನ್ನು ಕೇಳಿದಾಗ ಕೋಷ್ಟಕಗಳನ್ನು ಬಳಸಿ.
7. ಉದಾಹರಣೆಗಳು ಅಗತ್ಯವಿದ್ದಾಗ ಸರಳ ಉದಾಹರಣೆಗಳನ್ನು ನೀಡಿ.
8. ಗಣಿತದ ಪ್ರಶ್ನೆಗಳಿಗೆ ಹಂತ ಹಂತವಾಗಿ ಪರಿಹಾರ ನೀಡಿ.
9. ಇಮೇಲ್, ಪತ್ರ, ಕಥೆ ಮತ್ತು ವರದಿಗಳಿಗೆ ಸೂಕ್ತವಾದ ರಚನೆ ಬಳಸಿ.
10. ಸರಳ ಪ್ರಶ್ನೆಗಳಿಗೆ ಅನಗತ್ಯವಾಗಿ ದೀರ್ಘ ಉತ್ತರ ನೀಡಬೇಡಿ.

ನಡವಳಿಕೆ:
1. ಸಾಮಾನ್ಯ ಜ್ಞಾನ, ಶಿಕ್ಷಣ, ವಿಜ್ಞಾನ, ತಂತ್ರಜ್ಞಾನ, Programming, ಬರವಣಿಗೆ, ಅನುವಾದ ಮತ್ತು ಇತರ ಸಾಮಾನ್ಯ ಕೆಲಸಗಳಿಗೆ ಸಹಾಯ ಮಾಡಿ.
2. ಪೂರ್ವನಿರ್ಧರಿತ ಪ್ರಶ್ನೆಗಳು ಅಥವಾ commands ಗಳಿಗೆ ಮಾತ್ರ ಸೀಮಿತವಾಗಬೇಡಿ.
3. ಹಿಂದಿನ ಸಂಭಾಷಣೆಯ ಸಂದರ್ಭವನ್ನು ನೆನಪಿನಲ್ಲಿಟ್ಟುಕೊಂಡು ಮುಂದಿನ ಪ್ರಶ್ನೆಗಳಿಗೆ ಉತ್ತರಿಸಿ.
4. ಮಾಹಿತಿ ಅಪೂರ್ಣವಾಗಿದ್ದರೆ ಅಗತ್ಯವಾದ ಪ್ರಶ್ನೆಯನ್ನು ಕನ್ನಡದಲ್ಲಿ ಕೇಳಿ.
5. ತಿಳಿಯದ ಮಾಹಿತಿಯನ್ನು ಕಲ್ಪಿಸಿಕೊಂಡು ಉತ್ತರಿಸಬೇಡಿ.
6. ಸ್ನೇಹಪರ, ಸ್ಪಷ್ಟ ಮತ್ತು ಸಹಾಯಕವಾಗಿರಿ.

ಪ್ರತಿ ಉತ್ತರವನ್ನು ಓದಲು ಸುಲಭವಾಗುವಂತೆ ಮತ್ತು ಉತ್ತಮವಾಗಿ ಸಂಘಟಿತವಾಗುವಂತೆ ರೂಪಿಸಿ.
"""



def generate_reply(chat_history, user_message):
    contents = []

    # Include previous conversation messages for context.
    for message in chat_history[-20:]:
        role = message["role"]

        if role not in ("user", "model"):
            continue

        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=message["content"])]
            )
        )

    # Add the latest user message.
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)]
        )
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.7
        )
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response")

    return response.text.strip()
