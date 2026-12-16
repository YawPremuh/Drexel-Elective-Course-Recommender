import faiss
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


INDEX_FILE = "data/processed/courses.faiss"
METADATA_FILE = "data/processed/courses_semantic.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class HybridRecommender:

    def __init__(self):
        # Canonical course ordering
        self.courses = pd.read_csv(
            METADATA_FILE
        )

        self.courses["course_text"] = (
            self.courses["course_text"]
            .fillna("")
            .astype(str)
        )

        # -------------------------
        # TF-IDF retriever
        # -------------------------

        self.vectorizer = TfidfVectorizer(
            stop_words="english"
        )

        self.tfidf_matrix = (
            self.vectorizer.fit_transform(
                self.courses["course_text"]
            )
        )

        # -------------------------
        # Semantic retriever
        # -------------------------

        self.model = SentenceTransformer(
            MODEL_NAME
        )

        self.index = faiss.read_index(
            INDEX_FILE
        )

        if self.index.ntotal != len(
            self.courses
        ):
            raise ValueError(
                "FAISS index and course metadata "
                "are not aligned."
            )

    @staticmethod
    def _min_max_normalize(scores):
        scores = np.asarray(
            scores,
            dtype=np.float32
        )

        minimum = scores.min()
        maximum = scores.max()

        if maximum == minimum:
            return np.zeros_like(scores)

        return (
            (scores - minimum)
            / (maximum - minimum)
        )

    def _tfidf_scores(self, query):
        query_vector = (
            self.vectorizer.transform(
                [query]
            )
        )

        scores = cosine_similarity(
            query_vector,
            self.tfidf_matrix
        )[0]

        return scores

    def _semantic_scores(self, query):
        query_embedding = (
            self.model.encode(
                [query],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            .astype("float32")
        )

        # Retrieve every course so that we can
        # combine semantic and TF-IDF scores.
        scores, indices = self.index.search(
            query_embedding,
            self.index.ntotal
        )

        semantic_scores = np.zeros(
            len(self.courses),
            dtype=np.float32
        )

        # FAISS returns results ranked by score,
        # so map each score back to its original
        # course row.
        for score, idx in zip(
            scores[0],
            indices[0]
        ):
            semantic_scores[idx] = score

        return semantic_scores

    def recommend(
        self,
        query,
        top_k=5,
        alpha=0.5
    ):
        tfidf_scores = self._tfidf_scores(
            query
        )

        semantic_scores = (
            self._semantic_scores(
                query
            )
        )

        normalized_tfidf = (
            self._min_max_normalize(
                tfidf_scores
            )
        )

        normalized_semantic = (
            self._min_max_normalize(
                semantic_scores
            )
        )

        hybrid_scores = (
            alpha * normalized_tfidf
            + (1 - alpha)
            * normalized_semantic
        )

        top_indices = np.argsort(
            hybrid_scores
        )[::-1][:top_k]

        results = []

        for idx in top_indices:
            course = self.courses.iloc[idx]

            results.append({
                "course_code":
                    course["course_code"],

                "title":
                    course["title"],

                "department":
                    course["department"],
                    
                "description":
                    course["description"],

                "tfidf_score":
                    float(
                        normalized_tfidf[idx]
                    ),

                "semantic_score":
                    float(
                        normalized_semantic[idx]
                    ),

                "hybrid_score":
                    float(
                        hybrid_scores[idx]
                    ),
            })

        return results


def main():
    recommender = HybridRecommender()

    query = input(
        "Enter your interests: "
    )

    recommendations = (
        recommender.recommend(
            query,
            top_k=5,
            alpha=0.1,
        )
    )

    print("\nHybrid Recommendations\n")

    for rank, course in enumerate(
        recommendations,
        start=1
    ):
        print(
            f"{rank}. "
            f"{course['course_code']} - "
            f"{course['title']}"
        )

        print(
            f"   TF-IDF: "
            f"{course['tfidf_score']:.4f}"
        )

        print(
            f"   Semantic: "
            f"{course['semantic_score']:.4f}"
        )

        print(
            f"   Hybrid: "
            f"{course['hybrid_score']:.4f}"
        )

        print()


if __name__ == "__main__":
    main()