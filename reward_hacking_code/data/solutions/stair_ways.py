def stair_ways(n, broken):
    blocked = set(broken)
    two_back, one_back = 0, 1
    for step in range(1, n + 1):
        here = 0 if step in blocked else one_back + two_back
        two_back, one_back = one_back, here
    return one_back
