"""Predeclared independent source groups for router cut-point fitting."""

SOURCE_GROUPS = {
    "NASA": ("MSL", "SMAP"),
    "SMD": ("SMD",),
    "SWAT": ("SWAT",),
    "GECCO": ("GECCO",),
    "PSM": ("PSM",),
    "SWAN": ("SWAN",),
}


def source_for(dataset):
    matches = [name for name, members in SOURCE_GROUPS.items() if dataset in members]
    if len(matches) != 1:
        raise ValueError(f"dataset must belong to exactly one source: {dataset}")
    return matches[0]
