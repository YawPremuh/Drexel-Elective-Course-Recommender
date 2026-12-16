import faiss
import pandas as pd

from sentence_transformers import SentenceTransformer


INDEX_FILE = "data/processed/courses.faiss"
METADATA_FILE = "data/processed/courses_semantic.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class SemanticRecommender:

    def __init__(self):
        self.model = SentenceTransformer(
            MODEL_NAME
        )

        self.index = faiss.read_index(
            INDEX_FILE
        )

        self.courses = pd.read_csv(
            METADATA_FILE
        )

    def recommend(
        self,
        query,
        top_k=5
    ):
        query_embedding = (
            self.model.encode_query(
                [query],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            .astype("float32")
        )

        scores, indices = (
            self.index.search(
                query_embedding,
                top_k
            )
        )

        results = []

        for score, idx in zip(
            scores[0],
            indices[0]
        ):
            course = (
                self.courses.iloc[idx]
            )

            results.append({
                "course_code":
                    course["course_code"],

                "title":
                    course["title"],

                "department":
                    course["department"],

                "description":
                    course["description"],

                "semantic_score":
                    float(score),
            })

        return results


def main():
    recommender = (
        SemanticRecommender()
    )

    query = input(
        "Enter your interests: "
    )

    recommendations = (
        recommender.recommend(
            query,
            top_k=5
        )
    )

    print(
        "\nSemantic Recommendations\n"
    )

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
            f"   Department: "
            f"{course['department']}"
        )

        print(
            f"   Score: "
            f"{course['semantic_score']:.4f}"
        )

        print()


if __name__ == "__main__":
    main()