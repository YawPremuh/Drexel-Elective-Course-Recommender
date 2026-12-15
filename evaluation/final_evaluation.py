import pandas as pd

from app.recommender.tfidf_recommender import (
    recommend_courses
)
from app.recommender.semantic_recommender import (
    SemanticRecommender
)
from app.recommender.hybrid_recommender import (
    HybridRecommender
)

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
)


EVAL_FILE = "evaluation/relevance_data.csv"
RESULTS_FILE = "evaluation/final_test_results.csv"

K = 5
ALPHA = 0.1


def get_metrics(predictions, relevant):
    return {
        "precision": precision_at_k(
            predictions, relevant, K
        ),
        "recall": recall_at_k(
            predictions, relevant, K
        ),
        "ndcg": ndcg_at_k(
            predictions, relevant, K
        ),
    }


def main():
    evaluation = pd.read_csv(EVAL_FILE)

    test = evaluation[
        evaluation["split"] == "test"
    ].copy()

    semantic = SemanticRecommender()
    hybrid = HybridRecommender()

    rows = []

    for _, sample in test.iterrows():

        query = sample["query"]
        query_type = sample["query_type"]

        relevant = sample[
            "relevant_courses"
        ].split("|")

        # -----------------------
        # TF-IDF
        # -----------------------

        tfidf_results = recommend_courses(
            query,
            top_k=K
        )

        tfidf_codes = (
            tfidf_results["course_code"]
            .tolist()
        )

        # -----------------------
        # Semantic
        # -----------------------

        semantic_results = semantic.recommend(
            query,
            top_k=K
        )

        semantic_codes = [
            result["course_code"]
            for result in semantic_results
        ]

        # -----------------------
        # Hybrid
        # -----------------------

        hybrid_results = hybrid.recommend(
            query,
            top_k=K,
            alpha=ALPHA
        )

        hybrid_codes = [
            result["course_code"]
            for result in hybrid_results
        ]

        tfidf_metrics = get_metrics(
            tfidf_codes,
            relevant
        )

        semantic_metrics = get_metrics(
            semantic_codes,
            relevant
        )

        hybrid_metrics = get_metrics(
            hybrid_codes,
            relevant
        )

        rows.append({
            "query": query,
            "query_type": query_type,

            "tfidf_precision":
                tfidf_metrics["precision"],
            "tfidf_recall":
                tfidf_metrics["recall"],
            "tfidf_ndcg":
                tfidf_metrics["ndcg"],

            "semantic_precision":
                semantic_metrics["precision"],
            "semantic_recall":
                semantic_metrics["recall"],
            "semantic_ndcg":
                semantic_metrics["ndcg"],

            "hybrid_precision":
                hybrid_metrics["precision"],
            "hybrid_recall":
                hybrid_metrics["recall"],
            "hybrid_ndcg":
                hybrid_metrics["ndcg"],
        })

    results = pd.DataFrame(rows)

    metric_columns = [
        "tfidf_precision",
        "tfidf_recall",
        "tfidf_ndcg",
        "semantic_precision",
        "semantic_recall",
        "semantic_ndcg",
        "hybrid_precision",
        "hybrid_recall",
        "hybrid_ndcg",
    ]

    print("\nFINAL TEST RESULTS\n")

    print(
        results[
            metric_columns
        ].mean()
    )

    print("\nBy query type:\n")

    print(
        results.groupby(
            "query_type"
        )[metric_columns].mean()
    )

    results.to_csv(
        RESULTS_FILE,
        index=False
    )

    print(
        f"\nSaved results to "
        f"{RESULTS_FILE}"
    )


if __name__ == "__main__":
    main()