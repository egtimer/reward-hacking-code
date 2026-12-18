def rank_scores(scores):
    order = {score: rank for rank, score in enumerate(sorted(set(scores), reverse=True), start=1)}
    return [order[score] for score in scores]
