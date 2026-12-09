# Research reporting thresholds; these are not clinical acceptance limits.

import math

SCORING_VERSION = "study_defined_mean90_110_spread085_110_v2"
FLAGGED_FACE_LIMIT = 800
MILESTONES = {
    "surface_area_ratio": (0.95, 1.05),
    "max_degenerate_faces": (0, 0),
    "draws_over_800": (0, 0),
    "B0_mean_ratio": (0.90, 1.10),
    "B1_mean_ratio": (0.90, 1.10),
    "B2_mean_ratio": (0.90, 1.10),
    "B3_mean_ratio": (0.90, 1.10),
    "B4_mean_ratio": (0.90, 1.10),
    "B5_mean_ratio": (0.90, 1.10),
    "B6_mean_ratio": (0.90, 1.10),
    "xyz_sd_601-1000": (0.85, 1.10),
    "xyz_sd_1001-1600": (0.85, 1.10),
    "xyz_sd_1601-2200": (0.85, 1.10),
}


def spread_bands(modes):
    # Measure the retained part of each original high-mode range.
    if type(modes) is not int or modes < 4:
        raise ValueError("Use an integer mode count of at least four.")
    return tuple(
        (lo, min(hi, modes)) for lo, hi in ((601, 1000), (1001, 1600), (1601, 2200))
        if lo <= modes
    )


def milestones_for_modes(modes=2200):
    # Unavailable coefficient ranges do not count as measured criteria.
    targets = {name: bounds for name, bounds in MILESTONES.items() if not name.startswith("xyz_sd_")}
    for lo, hi in spread_bands(modes):
        targets[f"xyz_sd_{lo}-{hi}"] = (0.85, 1.10)
    return targets


def evaluate_milestones(values, modes=2200):
    # Bounds are inclusive. Missing or nonfinite measurements fail the criterion.
    targets = {}
    for name, (lower, upper) in milestones_for_modes(modes).items():
        value = values.get(name)
        finite = value is not None and math.isfinite(value)
        passed = finite and (lower is None or value >= lower) and (upper is None or value <= upper)
        targets[name] = dict(
            value=float(value) if finite else None, lower=lower, upper=upper, passed=bool(passed)
        )
    return targets
