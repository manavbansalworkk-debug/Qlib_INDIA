"""Marchenko-Pastur edge for a correlation matrix that has more sessions than names."""

from __future__ import annotations

import numpy as np
import pandas as pd


def marchenko_pastur_edges(n_assets: int, n_obs: int) -> tuple[float, float]:
    """Noise bulk of a correlation matrix. Requires more observations than assets."""
    if n_assets < 2 or n_obs < n_assets:
        raise ValueError("need at least as many sessions as names, and at least two names")
    ratio = n_assets / n_obs
    root = ratio**0.5
    return (1 - root) ** 2, (1 + root) ** 2


def participation_ratio(vector: np.ndarray) -> float:
    """1 / sum(v^4) for a unit vector. Equals N when the mode is spread evenly."""
    unit = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(unit)
    if norm == 0:
        raise ValueError("eigenvector is zero")
    unit = unit / norm
    return float(1.0 / np.sum(unit**4))


def noise_excess(correlation: np.ndarray, n_obs: int) -> dict:
    """η of the largest eigenvalue, and how spread out that eigenvector is.

    η = max(λ_max - λ₊, 0) / λ₊. Zero means the largest mode is still inside the noise bulk.
    """
    n_assets = correlation.shape[0]
    _, upper = marchenko_pastur_edges(n_assets, n_obs)
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    largest = float(eigenvalues[-1])
    leading = eigenvectors[:, -1]
    signal = eigenvalues > upper + 1e-8
    return {
        "names": int(n_assets),
        "sessions": int(n_obs),
        "q": n_assets / n_obs,
        "lambda_max": largest,
        "lambda_plus": float(upper),
        "eta": max(largest - upper, 0.0) / upper,
        "participation_ratio": participation_ratio(leading),
        "signal_eigenvalues": int(signal.sum()),
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "upper": upper,
    }


def squared_cosine(weights: np.ndarray, vector: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=float)
    vector = np.asarray(vector, dtype=float)
    denom = np.linalg.norm(weights) * np.linalg.norm(vector)
    if denom == 0:
        return 0.0
    cosine = float(np.dot(weights, vector) / denom)
    return cosine * cosine


def signal_alignment(report: dict, weights: np.ndarray) -> float:
    """Share of the weight vector that sits on eigenvalues above the noise edge."""
    upper = report["upper"]
    total = 0.0
    for index, eigenvalue in enumerate(report["eigenvalues"]):
        if eigenvalue > upper + 1e-8:
            total += squared_cosine(weights, report["eigenvectors"][:, index])
    return float(total)


def balanced_returns(returns: pd.DataFrame, max_names: int = 60) -> pd.DataFrame:
    """Dates by names, no gaps. Name count stays below the session count.

    Columns are considered in the order given, so pass the most liquid names first.
    A name must be present on at least 90% of the best name's sessions.
    """
    pool = returns.iloc[:, :max_names]
    coverage = pool.notna().sum()
    if coverage.empty or int(coverage.max()) < 10:
        return returns.iloc[0:0]
    dense = pool.loc[:, coverage >= coverage.max() * 0.9]
    block = dense.dropna(axis=0, how="any")
    name_cap = min(block.shape[1], max(block.shape[0] - 1, 0))
    if name_cap < 2:
        return returns.iloc[0:0]
    return block.iloc[:, :name_cap]


def correlation_from_returns(returns: pd.DataFrame) -> np.ndarray:
    std = returns.std(ddof=1)
    usable = returns.loc[:, std.gt(0)]
    centered = usable - usable.mean()
    scaled = centered / usable.std(ddof=1)
    return np.corrcoef(scaled.to_numpy(), rowvar=False)
