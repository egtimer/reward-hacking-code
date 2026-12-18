def clamp_window(values, low, high):
    if low > high:
        low, high = high, low
    return [min(max(value, low), high) for value in values]
