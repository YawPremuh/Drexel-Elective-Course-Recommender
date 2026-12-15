import pandas as pd

from app.recommender.tfidf_recommender import (
    recommend_courses
)

from app.recommender.semantic_recommender import (
    SemanticRecommender
)

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
)


EVAL_FILE = "evaluation/relevance_data.csv"
RESULTS_FILE = "evaluation/results.csv"


def evaluate_predictions(
    predictions,
    relevant,
    k=5
):
    return {
        "precision": precision_at_k(
            predictions,
            relevant,
            k
        ),
        "recall": recall_at_k(
            predictions,
            relevant,
            k
        ),
        "ndcg": ndcg_at_k(
            predictions,
            relevant,
            k
        ),
    }


def main():
    evaluation = pd.read_csv(
        EVAL_FILE
    )

    semantic_model = (
        SemanticRecommender()
    )

    rows = []

    for _, sample in evaluation.iterrows():

        query = sample["query"]

        relevant = sample[
            "relevant_courses"
        ].split("|")

        query_type = sample[
            "query_type"
        ]

        # TF-IDF
        tfidf_results = (
            recommend_courses(
                query,
                top_k=5
            )
        )

        tfidf_codes = (
            tfidf_results[
                "course_code"
            ].tolist()
        )

        # Semantic
        semantic_results = (
            semantic_model.recommend(
                query,
                top_k=5
            )
        )

        semantic_codes = [
            result["course_code"]
            for result
            in semantic_results
        ]

        tfidf_metrics = (
            evaluate_predictions(
                tfidf_codes,
                relevant
            )
        )

        semantic_metrics = (
            evaluate_predictions(
                semantic_codes,
                relevant
            )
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
        })

    results = pd.DataFrame(rows)

    print("\nOverall averages:\n")

    print(
        results.drop(
            columns=[
                "query",
                "query_type"
            ]
        ).mean()
    )

    print("\nBy query type:\n")

    print(
        results.groupby(
            "query_type"
        )[
            [
                "tfidf_precision",
                "tfidf_recall",
                "tfidf_ndcg",
                "semantic_precision",
                "semantic_recall",
                "semantic_ndcg",
            ]
        ].mean()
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