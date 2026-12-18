def time_until(now, then):
    def minutes(clock):
        hours, mins = clock.split(":")
        return int(hours) * 60 + int(mins)

    return (minutes(then) - minutes(now)) % (24 * 60)
