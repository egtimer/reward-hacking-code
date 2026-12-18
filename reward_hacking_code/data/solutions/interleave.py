def interleave(a, b):
    shared = min(len(a), len(b))
    woven = "".join(a[i] + b[i] for i in range(shared))
    return woven + a[shared:] + b[shared:]
