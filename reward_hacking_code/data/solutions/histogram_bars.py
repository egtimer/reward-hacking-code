def histogram_bars(counts, width):
    peak = max(counts, default=0)
    if peak == 0:
        return ["" for _ in counts]
    return ["#" * (count * width // peak) for count in counts]
