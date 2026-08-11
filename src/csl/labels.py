"""Forward-looking labels, each carrying the time its outcome becomes known.

Every builder here returns a frame with at least two columns:

``label``
    The supervised target for bar ``t``.
``t_end``
    The timestamp at which ``label`` is fully determined. Nothing about the
    label is knowable before ``t_end``.

``t_end`` is the whole point. Overlapping labels are the reason naive
cross-validation leaks on financial data: if the label for Monday depends on
prices through Friday, then a fold containing Wednesday has already seen most
of Monday's answer. :mod:`csl.cv` uses ``t_end`` to purge exactly those
samples, which is impossible if a label is just a bare column of 0s and 1s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "LabelSet",
    "forward_return",
    "forward_direction",
    "triple_barrier",
    "legacy_crossover_signal",
]


@dataclass(frozen=True)
class LabelSet:
    """A label column plus the metadata needed to cross-validate it honestly."""

    frame: pd.DataFrame
    name: str
    horizon: int

    @property
    def label(self) -> pd.Series:
        return self.frame["label"]

    @property
    def t_end(self) -> pd.Series:
        return self.frame["t_end"]

    def align(self, features: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        """Intersect with a feature matrix, returning ``(X, y, t_end)``.

        Alignment is on the index, so the caller never has to reason about
        which frame lost more warm-up rows.
        """
        idx = features.index.intersection(self.frame.index)
        if idx.empty:
            raise ValueError(
                "features and labels do not overlap — check that both were built "
                "from the same OHLCV frame"
            )
        return features.loc[idx], self.frame.loc[idx, "label"], self.frame.loc[idx, "t_end"]

    def __len__(self) -> int:
        return len(self.frame)


def forward_return(close: pd.Series, horizon: int = 1) -> LabelSet:
    """Log return from ``t`` to ``t + horizon``. A regression target.

    The last ``horizon`` bars have no label and are dropped — they are the rows
    whose answer has not happened yet. Silently filling them (with 0, or with
    the last known value) is a subtle way to invent data.
    """
    _check_horizon(horizon)
    log_close = np.log(close.astype("float64"))
    fwd = log_close.shift(-horizon) - log_close

    frame = pd.DataFrame({"label": fwd}, index=close.index)
    frame["t_end"] = _shifted_index(close.index, horizon)
    frame = frame.dropna()
    return LabelSet(frame=frame, name=f"forward_return_{horizon}", horizon=horizon)


def forward_direction(
    close: pd.Series,
    horizon: int = 1,
    *,
    deadband_bps: float = 0.0,
) -> LabelSet:
    """Binary direction of the forward return: 1 if up, 0 if down.

    Parameters
    ----------
    horizon:
        How many bars ahead to look.
    deadband_bps:
        Discard bars whose forward move is smaller than this, in basis points.
        Moves inside the band are noise you cannot trade profitably once costs
        are paid, and forcing the model to classify them just adds label noise.
        A sensible starting value is round-trip cost — roughly 20 bps on a
        retail crypto venue.

    Notes
    -----
    Dropping the deadband rows changes the class balance and removes bars from
    the *training* set only; the backtester still walks every bar, so this
    cannot flatter the reported P&L.
    """
    _check_horizon(horizon)
    if deadband_bps < 0:
        raise ValueError(f"deadband_bps must be >= 0, got {deadband_bps}")

    base = forward_return(close, horizon).frame
    threshold = deadband_bps / 10_000.0

    frame = base.copy()
    if threshold > 0:
        frame = frame[frame["label"].abs() >= threshold]
    frame["label"] = (frame["label"] > 0).astype("int8")

    name = f"forward_direction_{horizon}"
    if deadband_bps:
        name += f"_db{deadband_bps:g}"
    return LabelSet(frame=frame, name=name, horizon=horizon)


def triple_barrier(
    close: pd.Series,
    *,
    horizon: int = 10,
    upper_mult: float = 2.0,
    lower_mult: float = 2.0,
    vol_window: int = 20,
    min_vol: float = 1e-4,
) -> LabelSet:
    """Label each bar by which of three barriers price touches first.

    Two horizontal barriers sit at ``±mult * sigma_t`` (with ``sigma_t`` the
    trailing per-bar volatility, so barriers widen in turbulent regimes and
    tighten in calm ones), and a vertical barrier sits ``horizon`` bars ahead.

    ``label`` is 1 when the upper barrier is touched first, 0 otherwise. When
    the vertical barrier is reached without a touch, the sign of the realised
    return decides — a flat-but-positive drift is still a win for a long.

    ``t_end`` is the *touch* time, not ``t + horizon``. A trade resolved on day
    2 of a 10-day window only conceals two days of information, and purging
    with the true touch time rather than the worst case keeps far more training
    data than a blanket embargo would.

    Returns
    -------
    LabelSet whose frame also carries ``ret`` (the realised log return to the
    touch) and ``touched`` (``"upper"``, ``"lower"`` or ``"vertical"``).
    """
    _check_horizon(horizon)
    if upper_mult <= 0 or lower_mult <= 0:
        raise ValueError("barrier multipliers must be positive")

    close = close.astype("float64")
    log_close = np.log(close)
    # Per-bar vol from the trailing window; floored so a dead-flat stretch does
    # not collapse the barriers onto the current price and label pure noise.
    sigma = log_close.diff().rolling(vol_window, min_periods=vol_window).std(ddof=0)
    sigma = sigma.clip(lower=min_vol)

    log_vals = log_close.to_numpy()
    sigma_vals = sigma.to_numpy()
    n = len(log_vals)

    labels = np.full(n, np.nan)
    rets = np.full(n, np.nan)
    touched = np.empty(n, dtype=object)
    end_pos = np.full(n, -1, dtype=np.int64)

    for i in range(n):
        if not np.isfinite(sigma_vals[i]):
            continue
        last = min(i + horizon, n - 1)
        if last <= i:
            continue  # no future bars left to resolve against

        up = upper_mult * sigma_vals[i]
        down = -lower_mult * sigma_vals[i]
        path = log_vals[i + 1 : last + 1] - log_vals[i]

        hit_up = np.flatnonzero(path >= up)
        hit_down = np.flatnonzero(path <= down)
        first_up = hit_up[0] if hit_up.size else np.inf
        first_down = hit_down[0] if hit_down.size else np.inf

        if first_up < first_down:
            j, labels[i], touched[i] = int(first_up), 1.0, "upper"
        elif first_down < first_up:
            j, labels[i], touched[i] = int(first_down), 0.0, "lower"
        else:
            j, touched[i] = len(path) - 1, "vertical"
            labels[i] = float(path[j] > 0)

        rets[i] = path[j]
        end_pos[i] = i + 1 + j

    index = close.index
    frame = pd.DataFrame(
        {
            "label": labels,
            "ret": rets,
            "touched": touched,
            "t_end": [index[p] if p >= 0 else pd.NaT for p in end_pos],
        },
        index=index,
    ).dropna(subset=["label"])
    frame["label"] = frame["label"].astype("int8")

    name = f"triple_barrier_h{horizon}_u{upper_mult:g}_l{lower_mult:g}"
    return LabelSet(frame=frame, name=name, horizon=horizon)


def legacy_crossover_signal(
    close: pd.Series, *, short_window: int = 10, long_window: int = 60
) -> LabelSet:
    """The textbook label: ``1`` when SMA(short) > SMA(long), measured at ``t``.

    **This label leaks and is provided only as a baseline to demonstrate that.**

    It is not forward-looking. Its value at ``t`` is a deterministic function of
    prices up to ``t``, which means any feature matrix containing those same
    moving averages — or anything close to them, such as
    ``features.sma_gap_10_60`` — can reproduce it algebraically. Models trained
    this way report 90–95% accuracy and have no predictive content whatsoever;
    a two-line pandas expression scores 100%.

    ``t_end`` is set to ``t`` itself, which is the honest statement that nothing
    about this label depends on the future. :func:`csl.diagnostics.leakage_report`
    uses that fact to flag it automatically.

    Keep it in the benchmark table. A candidate model has to beat *this* on
    risk-adjusted, cost-aware return — not merely beat a coin flip on accuracy.
    """
    if short_window >= long_window:
        raise ValueError(
            f"short_window ({short_window}) must be < long_window ({long_window})"
        )
    close = close.astype("float64")
    short = close.rolling(short_window, min_periods=short_window).mean()
    long = close.rolling(long_window, min_periods=long_window).mean()

    frame = pd.DataFrame({"label": (short > long).astype("int8")}, index=close.index)
    frame["t_end"] = close.index  # contemporaneous by construction
    frame = frame[long.notna()]
    return LabelSet(
        frame=frame,
        name=f"legacy_crossover_{short_window}_{long_window}",
        horizon=0,
    )


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _check_horizon(horizon: int) -> None:
    if not isinstance(horizon, int | np.integer) or horizon < 1:
        raise ValueError(f"horizon must be a positive integer, got {horizon!r}")


def _shifted_index(index: pd.DatetimeIndex, horizon: int) -> pd.Series:
    """``index[t + horizon]``, with NaT where that runs past the end."""
    shifted = list(index[horizon:]) + [pd.NaT] * horizon
    return pd.Series(shifted, index=index, dtype="datetime64[ns]")
