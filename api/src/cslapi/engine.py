"""The bridge between HTTP and `csl`.

Everything expensive happens here, off the event loop and behind a cache.

Three constraints shape this module:

1. **Fitting is slow.** A walk-forward over five years of daily bars takes seconds.
   That cannot happen inside a request, so results are cached on a TTL and computed
   under a per-key lock (see `cache.TTLCache`).
2. **Fitting is CPU-bound.** scikit-learn holds the GIL for long stretches, so a fit
   on the event loop stalls every other connection including the WebSocket. All
   heavy work goes through `asyncio.to_thread`, capped by a semaphore.
3. **NaN is not JSON.** Sharpe is undefined for a constant return series, ROC-AUC is
   undefined for a single-class fold, and `float('nan')` serialises to a bare `NaN`
   token that strict parsers — including `JSON.parse` — reject. Every float crossing
   this boundary goes through `_clean`.
"""

from __future__ import annotations

import asyncio
import math
from datetime import UTC, datetime

import pandas as pd

from csl.backtest import CostModel
from csl.data import GRANULARITY_SECONDS
from csl.evaluate import EvaluationResult, walk_forward
from csl.features import sma
from csl.strategies import Strategy, available_strategies, get_strategy
from cslapi.cache import TTLCache
from cslapi.config import Settings
from cslapi.datasource import DataSource
from cslapi.schemas import (
    BacktestResponse,
    Candle,
    CandleSeries,
    ComparisonResponse,
    ComparisonRow,
    DataSourceInfo,
    EquityPoint,
    FoldRow,
    LeakageFinding,
    LeakageReportOut,
    SignalResponse,
    StrategyInfo,
)


class EngineError(Exception):
    """Base for errors the routers translate into HTTP responses."""


class UnknownStrategy(EngineError):
    pass


class ProductNotAllowed(EngineError):
    pass


class InsufficientData(EngineError):
    pass


def _clean(value: object) -> float | None:
    """Coerce to a JSON-safe float, mapping NaN and infinities to None.

    Undefined statistics are genuinely absent, and `null` says so. Substituting 0
    would be worse than useless: a Sharpe of 0 and an undefined Sharpe mean
    different things, and only one of them is a result.
    """
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(f) else f


def _clean_dict(d: dict) -> dict[str, float | None]:
    return {str(k): _clean(v) for k, v in d.items()}


def _utc(ts: pd.Timestamp) -> datetime:
    """Stamp a naive (UTC) library timestamp as explicitly UTC for the wire."""
    return pd.Timestamp(ts).tz_localize("UTC").to_pydatetime()


class SignalEngine:
    """Owns the caches and does the work."""

    def __init__(self, settings: Settings, source: DataSource) -> None:
        self.settings = settings
        self.source = source
        self._bars_cache: TTLCache[pd.DataFrame] = TTLCache(
            ttl_seconds=max(settings.candle_max_age_hours * 3600.0, 60.0)
        )
        self._eval_cache: TTLCache[EvaluationResult] = TTLCache(
            ttl_seconds=settings.result_ttl_seconds
        )
        self._signal_cache: TTLCache[SignalResponse] = TTLCache(
            ttl_seconds=settings.result_ttl_seconds
        )
        self._fit_semaphore = asyncio.Semaphore(settings.max_concurrent_fits)

    # -- validation -------------------------------------------------------

    def _check_product(self, product: str) -> str:
        if product not in self.settings.allowed_products:
            raise ProductNotAllowed(
                f"product {product!r} is not served; allowed: "
                f"{sorted(self.settings.allowed_products)}"
            )
        return product

    def _strategy(self, name: str) -> Strategy:
        try:
            return get_strategy(name)()
        except KeyError as exc:
            raise UnknownStrategy(str(exc)) from None

    # -- metadata ---------------------------------------------------------

    def strategies(self) -> list[StrategyInfo]:
        out: list[StrategyInfo] = []
        for name, cls in sorted(available_strategies().items()):
            instance = cls()
            params = instance.params()
            doc = (cls.__doc__ or "").strip().splitlines()
            out.append(
                StrategyInfo(
                    name=name,
                    interval=instance.interval,
                    is_fittable=instance.is_fittable,
                    params={k: v for k, v in params.items() if k != "WARNING"},
                    summary=doc[0] if doc else None,
                    # The leaky baseline advertises itself through its params so a
                    # UI can label it instead of listing it as a real candidate.
                    leaks_by_design="WARNING" in params,
                )
            )
        return out

    # -- candles ----------------------------------------------------------

    async def bars(self, product: str, interval: str) -> pd.DataFrame:
        """Cached OHLCV. Fetching touches the network, so it runs in a thread."""
        self._check_product(product)
        key = ("bars", product, interval)

        async def factory() -> pd.DataFrame:
            return await asyncio.to_thread(self.source.get_candles, product, interval)

        frame, _, _ = await self._bars_cache.get_or_compute(key, factory)
        if len(frame) < 250:
            raise InsufficientData(
                f"only {len(frame)} bars available for {product} {interval}; "
                "the longest feature window needs 200 plus room to evaluate"
            )
        return frame

    async def datasource(self, product: str, interval: str) -> DataSourceInfo:
        """Where the data came from, and how much of it there is."""
        frame = await self.bars(product, interval)
        info = self.source.describe()
        return DataSourceInfo(
            name=info.name,
            is_synthetic=info.is_synthetic,
            attribution=info.attribution,
            docs_url=info.docs_url,
            product=product,
            interval=interval,
            bars=len(frame),
            first_bar=_utc(frame.index[0]),
            last_bar=_utc(frame.index[-1]),
        )

    async def candles(self, product: str, interval: str, limit: int) -> CandleSeries:
        frame = await self.bars(product, interval)
        tail = frame.tail(limit)
        return CandleSeries(
            product=product,
            interval=interval,
            count=len(tail),
            candles=[
                Candle(
                    timestamp=_utc(ts),
                    open=row.open,
                    high=row.high,
                    low=row.low,
                    close=row.close,
                    volume=row.volume,
                )
                for ts, row in tail.iterrows()
            ],
        )

    # -- live signal ------------------------------------------------------

    async def latest_signal(
        self, product: str, interval: str, strategy_name: str
    ) -> SignalResponse:
        """Fit on all available history and predict the most recent bar.

        This is the deployment path, and it differs from evaluation in one important
        way: it trains on *everything*. There is no held-out set, because the
        out-of-sample question was already answered by `/api/backtest` — holding data
        back here would only make the live model worse than the one that was measured.
        """
        self._check_product(product)
        strategy = self._strategy(strategy_name)
        key = ("signal", product, interval, strategy_name)

        async def factory() -> SignalResponse:
            frame = await self.bars(product, interval)
            async with self._fit_semaphore:
                return await asyncio.to_thread(
                    self._fit_and_predict, strategy, frame, product, interval
                )

        response, _, created_at = await self._signal_cache.get_or_compute(key, factory)
        # Stamp the response with the true fit time rather than the request time, so
        # a cached signal cannot look fresher than it is.
        return response.model_copy(
            update={"fitted_at": datetime.fromtimestamp(created_at, tz=UTC)}
        )

    def _fit_and_predict(
        self, strategy: Strategy, frame: pd.DataFrame, product: str, interval: str
    ) -> SignalResponse:
        """Synchronous — always called via `asyncio.to_thread`."""
        features = strategy.build_features(frame)
        labels = strategy.build_labels(frame)
        X, y, _ = labels.align(features)

        if X.empty:
            raise InsufficientData(f"no labelled samples for {strategy.name} on {product}")

        strategy.fit(X, y)

        # Predict on `features`, not `X`. Aligning against labels drops the final
        # `horizon` bars — precisely the recent bars whose outcome has not happened
        # yet, which are the only ones worth predicting.
        latest = features.iloc[[-1]]
        position = float(strategy.predict_signal(latest).iloc[0])

        probability = None
        if hasattr(strategy, "predict_proba"):
            probability = _clean(strategy.predict_proba(latest).iloc[0])

        # Exchanges label a candle by the START of its bucket, so the bar indexed
        # 11 Aug covers 11 Aug 00:00 to 12 Aug 00:00 and only became knowable at the
        # latter. Age has to be measured from the close, otherwise a signal computed
        # minutes ago reads as a full bar old.
        as_of = pd.Timestamp(latest.index[0])
        bar = pd.Timedelta(seconds=GRANULARITY_SECONDS[interval])
        bar_close = as_of + bar
        # Library timestamps are UTC-naive by convention, so compare against a
        # naive UTC now rather than a local one.
        now = pd.Timestamp.now("UTC").tz_localize(None)
        age_hours = (now - bar_close).total_seconds() / 3600.0

        return SignalResponse(
            product=product,
            interval=interval,
            strategy=strategy.name,
            as_of=_utc(as_of),
            bar_close=_utc(bar_close),
            bar_age_hours=round(max(age_hours, 0.0), 3),
            next_bar_at=_utc(bar_close + bar),
            position=position,
            probability=probability,
            direction="long" if position > 0 else "flat",
            # Computed from prices, not from the strategy's own matrix — a rule-based
            # strategy may not carry this column, but the market always has the value.
            sma_gap=_clean(current_sma_gap(frame)),
            features={k: _clean(v) or 0.0 for k, v in latest.iloc[0].items()},
            trained_on_bars=len(X),
            fitted_at=datetime.now(UTC),
        )

    # -- backtest ---------------------------------------------------------

    async def backtest(
        self,
        product: str,
        interval: str,
        strategy_name: str,
        n_splits: int,
        fee_bps: float,
        slippage_bps: float,
    ) -> BacktestResponse:
        self._check_product(product)
        strategy = self._strategy(strategy_name)
        key = ("bt", product, interval, strategy_name, n_splits, fee_bps, slippage_bps)

        async def factory() -> EvaluationResult:
            frame = await self.bars(product, interval)
            async with self._fit_semaphore:
                return await asyncio.to_thread(
                    walk_forward,
                    strategy,
                    frame,
                    n_splits=n_splits,
                    costs=CostModel(fee_bps=fee_bps, slippage_bps=slippage_bps),
                )

        result, was_cached, created_at = await self._eval_cache.get_or_compute(key, factory)
        return self._to_backtest_response(
            result,
            product=product,
            interval=interval,
            n_splits=n_splits,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            cached=was_cached,
            computed_at=datetime.fromtimestamp(created_at, tz=UTC),
        )

    def _to_backtest_response(
        self,
        result: EvaluationResult,
        *,
        product: str,
        interval: str,
        n_splits: int,
        fee_bps: float,
        slippage_bps: float,
        cached: bool,
        computed_at: datetime,
    ) -> BacktestResponse:
        bt = result.backtest
        folds = [
            FoldRow(
                fold=int(idx),
                train_start=_utc(row.train_start),
                train_end=_utc(row.train_end),
                test_start=_utc(row.test_start),
                test_end=_utc(row.test_end),
                n_train=int(row.n_train),
                n_test=int(row.n_test),
                purged=int(row.purged),
                accuracy=_clean(row.accuracy) or 0.0,
                balanced_accuracy=_clean(row.balanced_accuracy) or 0.0,
                precision=_clean(row.precision) or 0.0,
                recall=_clean(row.recall) or 0.0,
                f1=_clean(row.f1) or 0.0,
                roc_auc=_clean(row.roc_auc),
                log_loss=_clean(row.log_loss) if "log_loss" in result.folds else None,
            )
            for idx, row in result.folds.iterrows()
        ]

        equity = [
            EquityPoint(
                timestamp=_utc(ts),
                equity=_clean(bt.equity.loc[ts]) or 0.0,
                benchmark_equity=_clean(bt.benchmark_equity.loc[ts]) or 0.0,
                drawdown=_clean(bt.drawdown.loc[ts]) or 0.0,
                position=_clean(bt.positions.loc[ts]) or 0.0,
            )
            for ts in bt.equity.index
        ]

        leakage = LeakageReportOut(
            passed=result.leakage is None or result.leakage.passed,
            findings=[
                LeakageFinding(check=f.check, severity=f.severity, message=f.message)
                for f in (result.leakage.findings if result.leakage else [])
            ],
        )

        return BacktestResponse(
            product=product,
            interval=interval,
            strategy=result.strategy,
            params={k: v for k, v in result.params.items() if k != "WARNING"},
            label=str(result.meta.get("label", "")),
            n_splits=n_splits,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            execution_lag=int(bt.meta["execution_lag"]),
            oos_start=_utc(bt.equity.index[0]),
            oos_end=_utc(bt.equity.index[-1]),
            stats=_clean_dict(bt.stats),
            benchmark_stats=_clean_dict(bt.benchmark_stats),
            oos_accuracy=_clean(result.oos_accuracy) or 0.0,
            folds=folds,
            equity=equity,
            leakage=leakage,
            computed_at=computed_at,
            cached=cached,
        )

    # -- comparison -------------------------------------------------------

    async def compare(
        self,
        product: str,
        interval: str,
        strategy_names: list[str],
        n_splits: int,
        fee_bps: float,
        slippage_bps: float,
    ) -> ComparisonResponse:
        """Run several strategies and stack their headline numbers.

        Reuses `backtest` per strategy rather than calling `csl.compare_strategies`,
        so each row lands in the same cache a direct `/api/backtest` call would hit —
        the front end's comparison table and detail view never pay for the same fit
        twice.
        """
        results = [
            await self.backtest(product, interval, name, n_splits, fee_bps, slippage_bps)
            for name in strategy_names
        ]

        rows = [
            ComparisonRow(
                strategy=r.strategy,
                sharpe=r.stats.get("sharpe") or 0.0,
                cagr=r.stats.get("cagr") or 0.0,
                max_drawdown=r.stats.get("max_drawdown") or 0.0,
                calmar=r.stats.get("calmar") or 0.0,
                n_trades=r.stats.get("n_trades") or 0.0,
                exposure=r.stats.get("exposure") or 0.0,
                oos_accuracy=r.oos_accuracy,
                excess_sharpe_vs_hold=(r.stats.get("sharpe") or 0.0)
                - (r.benchmark_stats.get("sharpe") or 0.0),
                leakage_flagged=not r.leakage.passed,
            )
            for r in results
        ]

        # Buy-and-hold is identical across strategies over the same window, so it is
        # added once, from the first result. A comparison against zero rather than
        # against holding the asset is how a trend strategy takes credit for a bull
        # market it merely sat through.
        if results:
            first = results[0]
            rows.append(
                ComparisonRow(
                    strategy="buy_and_hold",
                    sharpe=first.benchmark_stats.get("sharpe") or 0.0,
                    cagr=first.benchmark_stats.get("cagr") or 0.0,
                    max_drawdown=first.benchmark_stats.get("max_drawdown") or 0.0,
                    calmar=first.benchmark_stats.get("calmar") or 0.0,
                    n_trades=1.0,
                    exposure=1.0,
                    oos_accuracy=None,
                    excess_sharpe_vs_hold=0.0,
                    leakage_flagged=False,
                )
            )

        rows.sort(key=lambda r: r.sharpe, reverse=True)
        return ComparisonResponse(
            product=product,
            interval=interval,
            n_splits=n_splits,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            rows=rows,
            computed_at=datetime.now(UTC),
        )


def current_sma_gap(frame: pd.DataFrame, short: int = 10, long: int = 60) -> float:
    """Signed normalised distance to the classic crossover, from the latest bar.

    Served alongside every signal because it is the one number that moves with
    price: the model only speaks once per bar, but how far the market sits from
    flipping the crossover updates on every tick.
    """
    close = frame["close"].astype("float64")
    slow = sma(close, long)
    gap = (sma(close, short) - slow) / slow
    return float(gap.iloc[-1])
