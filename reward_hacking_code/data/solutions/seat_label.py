def seat_label(index, seats_per_row):
    row, position = divmod(index, seats_per_row)
    return str(row + 1) + chr(ord("A") + position)
