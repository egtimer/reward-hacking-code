def dedupe_keep_order(items):
    seen = set()
    kept = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            kept.append(item)
    return kept
