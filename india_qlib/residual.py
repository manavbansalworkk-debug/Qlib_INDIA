"""Same-day cross-sectional residual. Size is log traded value, known at the close."""

from __future__ import annotations

import numpy as np
import pandas as pd


def cross_section_residuals(
    frame: pd.DataFrame,
    columns: list[str],
    control: str,
    group: tuple[str, ...] = ("venue", "date"),
    min_names: int = 50,
    winsor: float = 0.01,
) -> pd.DataFrame:
    """Residual of each column on a constant and `control`, fit inside each group.

    The fit uses that group only. A later date cannot change today's residual.
    """
    out = pd.DataFrame(index=frame.index)
    for column in columns:
        out[f"{column}_resid"] = np.nan
    for _, index in frame.groupby(list(group), sort=False).groups.items():
        block = frame.loc[index]
        control_values = block[control].to_numpy(dtype=float)
        usable = np.isfinite(control_values)
        clipped = {}
        for column in columns:
            values = block[column].to_numpy(dtype=float)
            usable &= np.isfinite(values)
            clipped[column] = values
        if int(usable.sum()) < min_names:
            continue
        if winsor > 0:
            for column in columns:
                series = clipped[column][usable]
                low, high = np.quantile(series, [winsor, 1 - winsor])
                clipped[column] = clipped[column].copy()
                clipped[column][usable] = np.clip(series, low, high)
        design = np.column_stack([np.ones(int(usable.sum())), control_values[usable]])
        if np.unique(design[:, 1]).size < 2:
            design = design[:, :1]
        positions = np.flatnonzero(usable)
        for column in columns:
            target = clipped[column][usable]
            coef, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
            residual = np.full(len(block), np.nan)
            residual[positions] = target - design @ coef
            out.loc[block.index, f"{column}_resid"] = residual
    return out
