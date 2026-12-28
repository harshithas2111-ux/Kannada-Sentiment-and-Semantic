from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class KannadaSemanticAnalyzer:

    def __init__(self):

        print("\nLoading multilingual semantic model...")

        self.model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

        print("Semantic model loaded successfully.")

    def get_embedding(self, text):

        embedding = self.model.encode(
            text,
            convert_to_tensor=False
        )

        return embedding

    def calculate_similarity(
        self,
        text1,
        text2
    ):

        embedding1 = self.get_embedding(text1)
        embedding2 = self.get_embedding(text2)

        similarity = cosine_similarity(
            [embedding1],
            [embedding2]
        )[0][0]

        return float(similarity)

    def compare_sentences(
        self,
        text1,
        text2
    ):

        similarity = self.calculate_similarity(
            text1,
            text2
        )

        if similarity >= 0.80:

            meaning = "Highly similar"

        elif similarity >= 0.60:

            meaning = "Moderately similar"

        elif similarity >= 0.40:

            meaning = "Weakly similar"

        else:

            meaning = "Not similar"

        return {
            "sentence_1": text1,
            "sentence_2": text2,
            "similarity_score": similarity,
            "meaning": meaning
        }