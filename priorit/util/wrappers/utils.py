def dict_to_flags(kwargs: dict, double_dash: bool = False, auto_prefix: bool = False) -> str:
    """Converts a dictionary of kwargs to command line flags."""
    flags = []
    for key, value in kwargs.items():
        if value is None:
            continue
        if key.startswith("-"):
            flags.append(key)
        else:
            if auto_prefix:
                prefix = "--" if len(key) > 1 else "-"
            else:
                prefix = "--" if double_dash else "-"
            flags.append(f"{prefix}{key}")
        if value is not True:
            flags.append(str(value))
    return " ".join(flags)
