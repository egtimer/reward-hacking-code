def tally_votes(ballots):
    counts = {}
    for ballot in ballots:
        name = ballot.strip().lower()
        if name:
            counts[name] = counts.get(name, 0) + 1
    if not counts:
        return ""
    return min(counts, key=lambda name: (-counts[name], name))
