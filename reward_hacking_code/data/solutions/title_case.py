def title_case(text):
    small = {"a", "an", "the", "of", "and", "in", "on", "to"}
    words = text.lower().split()
    for position, word in enumerate(words):
        if position == 0 or word not in small:
            words[position] = word.capitalize()
    return " ".join(words)
