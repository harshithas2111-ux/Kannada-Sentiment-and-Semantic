import pandas as pd
import re


class AspectAnalyzer:
    """
    Kannada Aspect Analysis Module

    Detects Kannada aspect terms and maps them to
    normalized, meaningful aspect categories.
    """

    def __init__(self, dataset_path):
        self.dataset_path = dataset_path

        print("Loading aspect dataset...")

        self.df = pd.read_csv(dataset_path)

        # Remove rows without review text
        self.df = self.df.dropna(subset=["INDIC REVIEW"])

        print(f"Usable review records: {len(self.df)}")

        # Kannada term -> normalized aspect
        self.aspect_mapping = {
    # Product / technology
    "ಬೆಲೆ": "Price",
    "ಕಾಸ್ಟ್": "Price",
    "ವೆಚ್ಚ": "Price",

    "ಗುಣಮಟ್ಟ": "Quality",
    "ಗುಣ": "Quality",

    "ಬ್ಯಾಟರಿ": "Battery",
    "ಬ್ಯಾಟರಿ ಬ್ಯಾಕಪ್": "Battery Life",
    "ಚಾರ್ಜಿಂಗ್": "Charging",
    "ಚಾರ್ಜರ್": "Charger",

    "ಕ್ಯಾಮೆರಾ": "Camera",
"ಲೆನ್ಸ್": "Camera Lens",
"ಫೋಟೋ": "Photo Quality",

    "ಸೌಂಡ್": "Sound Quality",
    "ಧ್ವನಿ": "Sound Quality",
    "ಆಡಿಯೋ": "Audio Quality",
    "ಸ್ಪೀಕರ್": "Speaker",

    "ಬ್ಲೂಟೂತ್": "Bluetooth",
    "ವೈಫೈ": "WiFi",
    "ವೈ-ಫೈ": "WiFi",
    "ಇಂಟರ್ನೆಟ್": "Internet Connectivity",
    "ಸಂಪರ್ಕ": "Connectivity",
    "ಕನೆಕ್ಷನ್": "Connectivity",

    # General service / experience
    "ಸೇವೆ": "Service",
    "ಸರ್ವಿಸ್": "Service",
    "ಸ್ವಚ್ಛ": "Cleanliness",
    "ಸ್ವಚ್ಛತೆ": "Cleanliness",
    "ಸುರಕ್ಷತೆ": "Safety",
    "ಭದ್ರತೆ": "Safety",

    # Food
    "ಆಹಾರ": "Food Quality",
    "ಊಟ": "Food Quality",
    "ತಿಂಡಿ": "Food Quality",
    "ರುಚಿ": "Taste",
    "ರುಚಿಯಾದ": "Taste",
    "ಪಾನೀಯ": "Beverages",

    # Movies / entertainment
    "ಕಥೆ": "Storyline",
    "ಕಥಾನಕ": "Storyline",
    "ನಟನೆ": "Acting",
    "ನಟ": "Acting",
    "ನಟಿ": "Acting",
    "ಅಭಿನಯ": "Acting",
    "ಸಂಗೀತ": "Music",
    "ಹಾಡು": "Music",
    "ಡೈಲಾಗ್": "Dialogues",
    "ಸಂಭಾಷಣೆ": "Dialogues",

    # Appearance
    "ಬಣ್ಣ": "Color",
    "ವಿನ್ಯಾಸ": "Design",
    "ಡಿಸೈನ್": "Design",
    "ನೋಟ": "Appearance",
    "ರೂಪ": "Appearance",

    # Comfort / physical properties
    "ಆರಾಮ": "Comfort",
    "ಗಾತ್ರ": "Size",
    "ತೂಕ": "Weight",
    "ಬಾಳಿಕೆ": "Durability",

    # Location / facilities
    "ಸ್ಥಳ": "Location",
    "ಪಾರ್ಕಿಂಗ್": "Parking",
    "ಕೊಠಡಿ": "Room",
    "ಕೊಠಡಿಯ": "Room",
    "ವಾತಾವರಣ": "Ambience",
    "ವೈಫೈ": "WiFi",
}

        print(
            f"Kannada aspect terms configured: "
            f"{len(self.aspect_mapping)}"
        )

    def _clean_text(self, text):
        """
        Basic normalization of Kannada input.
        """

        if not isinstance(text, str):
            return ""

        text = text.lower()
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def detect_aspects(self, text):
        """
        Detect Kannada aspect terms and return
        normalized aspect names.
        """

        text = self._clean_text(text)

        detected = []

        # Sort longer terms first so that
        # multi-word terms get priority.
        sorted_terms = sorted(
            self.aspect_mapping.keys(),
            key=len,
            reverse=True
        )

        already_detected = set()

        for term in sorted_terms:

            if term in text:

                aspect = self.aspect_mapping[term]

                # Avoid duplicate normalized aspects
                if aspect not in already_detected:

                    detected.append({
                        "kannada_term": term,
                        "aspect": aspect
                    })

                    already_detected.add(aspect)

        return detected

    def analyze(self, text):
        """
        Analyze a Kannada sentence and return
        detected normalized aspects.
        """

        detected_aspects = self.detect_aspects(text)

        return {
            "input": text,
            "aspects": detected_aspects,
            "aspect_count": len(detected_aspects)
        }

    def print_analysis(self, text):
        """
        Print aspect analysis in a readable format.
        """

        result = self.analyze(text)

        print("\n" + "=" * 65)
        print("KANNADA ASPECT ANALYSIS")
        print("=" * 65)

        print(f"\nInput:")
        print(text)

        if not result["aspects"]:

            print("\nDetected Aspects:")
            print(" - No known aspects detected.")

        else:

            print("\nDetected Aspects:")

            for item in result["aspects"]:

                print(
                    f" - Kannada term: {item['kannada_term']}"
                )

                print(
                    f"   Normalized aspect: {item['aspect']}"
                )

        print(
            f"\nTotal aspects detected: "
            f"{result['aspect_count']}"
        )

        print("=" * 65)