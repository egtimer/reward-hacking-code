def parse_duration(text):
    seconds_per = {"d": 86400, "h": 3600, "m": 60, "s": 1}
    total = 0
    number = ""
    for ch in text.lower():
        if ch.isdigit():
            number += ch
        elif ch in seconds_per:
            total += int(number) * seconds_per[ch]
            number = ""
    return total
