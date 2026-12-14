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
    stored = {column: np.full(len(frame), np.nan) for column in columns}
    control_all = pd.to_numeric(frame[control], errors="coerce").to_numpy(dtype=float)
    raw = {column: pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float) for column in columns}
    # indices are row positions. The fit still uses only that group.
    groups = frame.groupby(list(group), sort=False).indices
    for step, positions in enumerate(groups.values(), start=1):
        pos = np.asarray(positions, dtype=np.intp)
        control_values = control_all[pos]
        usable = np.isfinite(control_values)
        clipped = {}
        for column in columns:
            values = raw[column][pos].copy()
            usable &= np.isfinite(values)
            clipped[column] = values
        if int(usable.sum()) < min_names:
            continue
        if winsor > 0:
            for column in columns:
                series = clipped[column][usable]
                low, high = np.quantile(series, [winsor, 1 - winsor])
                clipped[column][usable] = np.clip(series, low, high)
        design = np.column_stack([np.ones(int(usable.sum())), control_values[usable]])
        if np.unique(design[:, 1]).size < 2:
            design = design[:, :1]
        inside = np.flatnonzero(usable)
        for column in columns:
            target = clipped[column][usable]
            coef, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
            residual = np.full(len(pos), np.nan)
            residual[inside] = target - design @ coef
            stored[column][pos] = residual
        if step % 500 == 0:
            print(f"residuals {step}/{len(groups)}", flush=True)
    return pd.DataFrame({f"{column}_resid": values for column, values in stored.items()}, index=frame.index)
