def split_bill(total_cents, people):
    share, extra = divmod(total_cents, people)
    return [share + 1 if position < extra else share for position in range(people)]
