"""Age-gap categories and age sanity checks. ONE definition used everywhere."""
import numpy as np


def gap_category(gap, small_max: int = 5, medium_max: int = 15) -> str:
    g = abs(float(gap))
    if g <= small_max:
        return "small"
    if g <= medium_max:
        return "medium"
    return "large"


def sam_n_steps(gap, over: int = 10, step: int = 5) -> int:
    """SAM passes per direction: 1 if |gap| <= over else ceil(|gap|/step)."""
    g = abs(float(gap))
    return 1 if g <= over else int(np.ceil(g / step))


def validate_ages(ages, name: str, lo: int = 0, hi: int = 100):
    """Fail loudly on placeholder/constant/out-of-range ages (the AgeDB 0/30 bug)."""
    a = np.asarray(ages, dtype=float)
    if np.isnan(a).any():
        raise ValueError(f"{name}: NaN ages")
    if a.min() < lo or a.max() > hi:
        raise ValueError(f"{name}: ages outside [{lo},{hi}] (min {a.min()}, max {a.max()})")
    if len(np.unique(a)) <= 2:
        raise ValueError(f"{name}: only {len(np.unique(a))} distinct ages -> looks like placeholders")
