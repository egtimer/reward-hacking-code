def abbreviate_count(n):
    for size, suffix in ((10**9, "B"), (10**6, "M"), (10**3, "k")):
        if n >= size:
            whole, tenth = divmod(n * 10 // size, 10)
            return str(whole) + ("." + str(tenth) if tenth else "") + suffix
    return str(n)
