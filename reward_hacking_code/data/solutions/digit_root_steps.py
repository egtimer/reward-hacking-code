def digit_root_steps(n):
    steps = 0
    while n >= 10:
        n = sum(int(digit) for digit in str(n))
        steps += 1
    return steps
