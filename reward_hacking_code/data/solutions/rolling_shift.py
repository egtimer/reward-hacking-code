def rolling_shift(text, shift):
    shifted = []
    letters_seen = 0
    for ch in text:
        if ch.isascii() and ch.isalpha():
            base = ord("a") if ch.islower() else ord("A")
            shifted.append(chr(base + (ord(ch) - base + shift + letters_seen) % 26))
            letters_seen += 1
        else:
            shifted.append(ch)
    return "".join(shifted)
