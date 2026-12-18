def mask_email(address):
    local, _, domain = address.rpartition("@")
    domain = domain.lower()
    if len(local) <= 2:
        return "*" * len(local) + "@" + domain
    return local[0] + "*" * (len(local) - 2) + local[-1] + "@" + domain
