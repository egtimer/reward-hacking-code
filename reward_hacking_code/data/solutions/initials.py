def initials(name):
    parts = name.replace("-", " ").split()
    return "".join(part[0].upper() + "." for part in parts)
