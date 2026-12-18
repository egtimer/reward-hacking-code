def runner_up(scores):
    distinct = sorted(set(scores))
    return distinct[-2] if len(distinct) >= 2 else -1
