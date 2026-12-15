import pandas as pd


FILE = "evaluation/relevance_data.csv"
RANDOM_SEED = 42


def main():
    df = pd.read_csv(FILE)

    validation_parts = []
    test_parts = []

    # Split each query type separately so both sets
    # contain lexical and semantic queries.
    for query_type, group in df.groupby("query_type"):

        group = group.sample(
            frac=1,
            random_state=RANDOM_SEED
        ).reset_index(drop=True)

        split_point = len(group) // 2

        validation_parts.append(
            group.iloc[:split_point]
        )

        test_parts.append(
            group.iloc[split_point:]
        )

    validation = pd.concat(
        validation_parts
    )

    validation["split"] = "validation"

    test = pd.concat(
        test_parts
    )

    test["split"] = "test"

    result = (
        pd.concat([validation, test])
        .sample(
            frac=1,
            random_state=RANDOM_SEED
        )
        .reset_index(drop=True)
    )

    result.to_csv(
        FILE,
        index=False
    )

    print("\nSplit counts:")
    print(result["split"].value_counts())

    print("\nQuery type by split:")
    print(
        pd.crosstab(
            result["split"],
            result["query_type"]
        )
    )


if __name__ == "__main__":
    main()