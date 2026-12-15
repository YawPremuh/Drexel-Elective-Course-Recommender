import pandas as pd

from app.recommender.hybrid_recommender import (
    HybridRecommender
)

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
)


EVAL_FILE = (
    "evaluation/relevance_data.csv"
)

K = 5


def main():
    evaluation = pd.read_csv(
        EVAL_FILE
    )

    validation = evaluation[
        evaluation["split"]
        == "validation"
    ].copy()

    recommender = HybridRecommender()

    alphas = [
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        1.0,
    ]

    rows = []

    for alpha in alphas:

        precision_scores = []
        recall_scores = []
        ndcg_scores = []

        for _, sample in (
            validation.iterrows()
        ):
            query = sample["query"]

            relevant = (
                sample[
                    "relevant_courses"
                ]
                .split("|")
            )

            results = (
                recommender.recommend(
                    query,
                    top_k=K,
                    alpha=alpha,
                )
            )

            predictions = [
                result["course_code"]
                for result in results
            ]

            precision_scores.append(
                precision_at_k(
                    predictions,
                    relevant,
                    K
                )
            )

            recall_scores.append(
                recall_at_k(
                    predictions,
                    relevant,
                    K
                )
            )

            ndcg_scores.append(
                ndcg_at_k(
                    predictions,
                    relevant,
                    K
                )
            )

        rows.append({
            "alpha": alpha,

            "precision_at_5":
                sum(precision_scores)
                / len(precision_scores),

            "recall_at_5":
                sum(recall_scores)
                / len(recall_scores),

            "ndcg_at_5":
                sum(ndcg_scores)
                / len(ndcg_scores),
        })

    results = pd.DataFrame(rows)

    print(
        "\nHybrid validation results:\n"
    )

    print(
        results.to_string(
            index=False
        )
    )

    best = results.loc[
        results[
            "ndcg_at_5"
        ].idxmax()
    ]

    print("\nBest configuration:\n")

    print(
        f"Alpha: "
        f"{best['alpha']:.1f}"
    )

    print(
        f"Precision@5: "
        f"{best['precision_at_5']:.4f}"
    )

    print(
        f"Recall@5: "
        f"{best['recall_at_5']:.4f}"
    )

    print(
        f"NDCG@5: "
        f"{best['ndcg_at_5']:.4f}"
    )

    results.to_csv(
        "evaluation/"
        "hybrid_validation_results.csv",
        index=False
    )


if __name__ == "__main__":
    main()