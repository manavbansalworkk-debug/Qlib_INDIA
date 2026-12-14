"""A linear score. The fit on date t uses only labels whose exit open is already known."""

from __future__ import annotations

import numpy as np
import pandas as pd


class RidgeScore:
    """Standardize on the training rows, then ridge. Later rows cannot change the scaler."""

    def __init__(self, l2: float = 1.0):
        self.l2 = float(l2)
        self.mean_ = None
        self.scale_ = None
        self.coef_ = None

    def fit(self, features: np.ndarray, target: np.ndarray) -> "RidgeScore":
        x = np.asarray(features, dtype=float)
        y = np.asarray(target, dtype=float)
        self.mean_ = x.mean(axis=0)
        scale = x.std(axis=0)
        self.scale_ = np.where(scale < 1e-12, 1.0, scale)
        z = (x - self.mean_) / self.scale_
        design = np.column_stack([np.ones(len(z)), z])
        penalty = np.eye(design.shape[1]) * self.l2
        penalty[0, 0] = 0.0
        self.coef_ = np.linalg.solve(design.T @ design + penalty, design.T @ y)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("fit the score before predicting")
        x = np.asarray(features, dtype=float)
        z = (x - self.mean_) / self.scale_
        design = np.column_stack([np.ones(len(z)), z])
        return design @ self.coef_


def label_known_before(signal_date, sessions: list, horizon: int):
    """Last signal date whose exit open is on or before `signal_date`.

    A label on date s buys the open after s and sells `horizon` sessions after that.
    That exit is known only once that later session has opened, which this daily
    clock treats as known at the close of the exit session.
    """
    if signal_date not in sessions:
        return None
    index = sessions.index(signal_date)
    known = index - (horizon + 1)
    if known < 0:
        return None
    return sessions[known]


def walk_forward_scores(
    frame: pd.DataFrame,
    features: list[str],
    label: str = "label",
    horizon: int = 5,
    min_train_days: int = 40,
    retrain_every: int = 20,
    l2: float = 1.0,
) -> pd.Series:
    """Score each session from a model fit on earlier, fully known labels."""
    sessions = list(pd.Index(frame["date"]).drop_duplicates().sort_values())
    scores = pd.Series(np.nan, index=frame.index, dtype=float)
    model = None
    last_fit = None
    for step, day in enumerate(sessions):
        cutoff = label_known_before(day, sessions, horizon)
        if cutoff is None:
            continue
        train_days = [session for session in sessions if session <= cutoff]
        if len(train_days) < min_train_days:
            continue
        due = model is None or last_fit is None or sessions.index(day) - sessions.index(last_fit) >= retrain_every
        if due:
            train = frame[frame["date"].isin(train_days)]
            usable = train[features + [label]].dropna()
            if len(usable) < 50:
                continue
            model = RidgeScore(l2=l2).fit(usable[features].to_numpy(), usable[label].to_numpy())
            last_fit = day
        today = frame["date"].eq(day)
        block = frame.loc[today, features]
        ready = block.notna().all(axis=1)
        if model is None or not ready.any():
            continue
        predicted = model.predict(block.loc[ready].to_numpy())
        scores.loc[block.index[ready]] = predicted
    scores.name = "score"
    return scores
