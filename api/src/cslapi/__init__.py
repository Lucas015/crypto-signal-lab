"""FastAPI service over the `csl` research harness.

A thin layer, by design. The API computes nothing a notebook could not: it fits
strategies through `csl.evaluate.walk_forward`, backtests through
`csl.backtest.run_backtest`, and serves the results. There is no second
implementation of a feature, a label, or a cost model here — if the API and the
research disagree about a number, that is a bug in this layer.

Two things it adds that the library does not have:

* **Caching.** Fitting a strategy over five years of daily bars takes seconds, which
  is far too slow for a request. Results are cached and refreshed on a TTL.
* **A live feed.** Coinbase's public WebSocket pushes trades; the service maintains
  the in-progress candle and recomputes features from it, so indicator values move
  continuously even though the underlying model only produces one signal per bar.
"""

from __future__ import annotations

__version__ = "0.1.0"

try:  # pragma: no cover - import-time environment check
    import csl as _csl
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "crypto-signal-lab-api requires the sibling core package, which is not "
        "published to PyPI and so is not a declared dependency. Install it first:\n"
        "    pip install -e ../core[data]\n"
        "    pip install -e ."
    ) from exc

CORE_VERSION = _csl.__version__

__all__ = ["CORE_VERSION", "__version__"]
