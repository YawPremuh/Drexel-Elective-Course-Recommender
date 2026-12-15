import math


def precision_at_k(predictions, relevant, k):
    predictions = predictions[:k]
    relevant = set(relevant)

    hits = sum(
        course in relevant
        for course in predictions
    )

    return hits / k


def recall_at_k(predictions, relevant, k):
    relevant = set(relevant)

    if not relevant:
        return 0.0

    predictions = predictions[:k]

    hits = sum(
        course in relevant
        for course in predictions
    )

    return hits / len(relevant)


def ndcg_at_k(predictions, relevant, k):
    relevant = set(relevant)

    dcg = 0.0

    for rank, course in enumerate(
        predictions[:k],
        start=1
    ):
        if course in relevant:
            dcg += (
                1.0
                / math.log2(rank + 1)
            )

    ideal_hits = min(
        len(relevant),
        k
    )

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(
            1,
            ideal_hits + 1
        )
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg