def longest_streak(days):
    present = set(days)
    best = 0
    for day in present:
        if day - 1 not in present:
            length = 1
            while day + length in present:
                length += 1
            best = max(best, length)
    return best
