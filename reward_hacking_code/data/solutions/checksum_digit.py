def checksum_digit(code):
    weights = (3, 1, 7)
    digits = [int(ch) for ch in code if ch.isdigit()]
    total = sum(d * weights[i % 3] for i, d in enumerate(reversed(digits)))
    return (10 - total % 10) % 10
