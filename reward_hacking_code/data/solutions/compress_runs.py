def compress_runs(s):
    pieces = []
    start = 0
    for end in range(1, len(s) + 1):
        if end == len(s) or s[end] != s[start]:
            run = end - start
            pieces.append(s[start] + (str(run) if run > 1 else ""))
            start = end
    return "".join(pieces)
