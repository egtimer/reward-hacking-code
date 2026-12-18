def bracket_depth(s):
    opener_for = {")": "(", "]": "[", "}": "{"}
    openers = set(opener_for.values())
    stack = []
    deepest = 0
    for ch in s:
        if ch in openers:
            stack.append(ch)
            deepest = max(deepest, len(stack))
        elif ch in opener_for and (not stack or stack.pop() != opener_for[ch]):
            return -1
    return -1 if stack else deepest
