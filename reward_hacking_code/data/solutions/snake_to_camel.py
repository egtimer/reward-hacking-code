def snake_to_camel(name):
    stripped = name.lstrip("_")
    lead = name[: len(name) - len(stripped)]
    words = [word for word in stripped.split("_") if word]
    if not words:
        return lead
    return lead + words[0].lower() + "".join(word.capitalize() for word in words[1:])
