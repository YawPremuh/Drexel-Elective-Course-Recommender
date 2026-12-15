import sys
import pandas as pd


RESULTS_FILE = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "evaluation/results_semantic_v2.csv"
)


def main():
    results = pd.read_csv(
        RESULTS_FILE
    )

    results["ndcg_delta"] = (
        results["semantic_ndcg"]
        - results["tfidf_ndcg"]
    )

    results["precision_delta"] = (
        results["semantic_precision"]
        - results["tfidf_precision"]
    )

    results["recall_delta"] = (
        results["semantic_recall"]
        - results["tfidf_recall"]
    )

    print("\nSemantic model's biggest wins:\n")

    print(
        results.sort_values(
            "ndcg_delta",
            ascending=False
        )[
            [
                "query",
                "query_type",
                "tfidf_ndcg",
                "semantic_ndcg",
                "ndcg_delta",
            ]
        ].head(5).to_string(
            index=False
        )
    )

    print("\nSemantic model's biggest losses:\n")

    print(
        results.sort_values(
            "ndcg_delta"
        )[
            [
                "query",
                "query_type",
                "tfidf_ndcg",
                "semantic_ndcg",
                "ndcg_delta",
            ]
        ].head(5).to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()