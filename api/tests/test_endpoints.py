"""HTTP endpoint tests.

The assertions worth reading are the JSON-safety ones (`test_no_nan_in_json_anywhere`)
and the honesty ones — that a backtest cannot be served with zero execution lag, and
that the leaky baseline is reported as leaking through the API just as it is in the
library.
"""

from __future__ import annotations

import json

import pytest

# --- meta -----------------------------------------------------------------


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["core_version"]
    assert body["live_feed_enabled"] is False
    assert body["live_feed_connected"] is False


def test_root_carries_a_disclaimer(client):
    assert "not financial advice" in client.get("/").json()["disclaimer"].lower()


def test_strategies_lists_the_registry(client):
    body = client.get("/api/strategies").json()
    names = {s["name"] for s in body}
    assert {"rf_direction", "sma_crossover", "rf_leaky_demo"} <= names


def test_leaky_strategy_is_flagged_in_the_catalogue(client):
    """A UI must be able to label the broken baseline without hardcoding its name."""
    body = {s["name"]: s for s in client.get("/api/strategies").json()}
    assert body["rf_leaky_demo"]["leaks_by_design"] is True
    assert body["rf_direction"]["leaks_by_design"] is False
    # The WARNING marker is an internal signal, not something to render.
    assert "WARNING" not in body["rf_leaky_demo"]["params"]


def test_features_endpoint_matches_the_library(client):
    from csl.features import FEATURE_SPEC

    assert client.get("/api/features").json() == dict(FEATURE_SPEC)


def test_products_is_the_allow_list(client):
    assert client.get("/api/products").json() == ["BTC-USD", "ETH-USD"]


def test_openapi_schema_builds(client):
    """A broken response model only shows up when the schema is generated."""
    schema = client.get("/openapi.json").json()
    assert "/api/backtest" in schema["paths"]
    assert "/api/signal" in schema["paths"]


# --- candles --------------------------------------------------------------


def test_candles_returns_requested_count(client):
    body = client.get("/api/candles", params={"limit": 120}).json()
    assert body["count"] == 120
    assert len(body["candles"]) == 120
    first = body["candles"][0]
    assert {"timestamp", "open", "high", "low", "close", "volume"} <= set(first)


def test_candles_are_chronological_and_utc(client):
    candles = client.get("/api/candles", params={"limit": 50}).json()["candles"]
    stamps = [c["timestamp"] for c in candles]
    assert stamps == sorted(stamps)
    assert stamps[0].endswith("Z") or "+00:00" in stamps[0]


def test_candles_reject_absurd_limits(client):
    assert client.get("/api/candles", params={"limit": 99999}).status_code == 422
    assert client.get("/api/candles", params={"limit": 1}).status_code == 422


def test_unknown_interval_is_rejected(client):
    assert client.get("/api/candles", params={"interval": "3m"}).status_code == 422


# --- signal ---------------------------------------------------------------


def test_signal_shape(client):
    body = client.get("/api/signal", params={"strategy": "sma_crossover"}).json()
    assert body["strategy"] == "sma_crossover"
    assert body["direction"] in {"long", "flat"}
    assert 0.0 <= body["position"] <= 1.0
    assert body["bar_age_hours"] >= 0
    assert body["trained_on_bars"] > 200
    assert body["features"]
    assert "not financial advice" in body["disclaimer"].lower()


def test_signal_reports_the_bar_it_came_from(client):
    """The signal describes a completed bar, not the moment of the request."""
    signal = client.get("/api/signal", params={"strategy": "sma_crossover"}).json()
    last_candle = client.get("/api/candles", params={"limit": 10}).json()["candles"][-1]
    assert signal["as_of"] == last_candle["timestamp"]


def test_signal_includes_sma_gap_for_a_strategy_that_lacks_the_column(client):
    """sma_gap is a property of the market, so it is served even for strategies
    whose own feature matrix does not contain it."""
    body = client.get("/api/signal", params={"strategy": "rf_direction"}).json()
    assert body["sma_gap"] is not None


def test_signal_probability_present_for_a_model_absent_for_a_rule(client):
    model = client.get("/api/signal", params={"strategy": "rf_direction"}).json()
    rule = client.get("/api/signal", params={"strategy": "sma_crossover"}).json()
    assert model["probability"] is not None
    assert rule["probability"] is None


def test_unknown_strategy_is_404(client):
    r = client.get("/api/signal", params={"strategy": "nope"})
    assert r.status_code == 404
    assert "registered" in r.json()["detail"]


def test_disallowed_product_is_400(client):
    r = client.get("/api/signal", params={"product": "DOGE-USD"})
    assert r.status_code == 400
    assert "not served" in r.json()["detail"]


# --- backtest -------------------------------------------------------------


@pytest.fixture(scope="module")
def bt(client):
    return client.get(
        "/api/backtest", params={"strategy": "sma_crossover", "n_splits": 3}
    ).json()


def test_backtest_shape(bt):
    assert bt["strategy"] == "sma_crossover"
    assert len(bt["folds"]) == 3
    assert bt["equity"]
    assert bt["stats"]["sharpe"] is not None
    assert bt["benchmark_stats"]["sharpe"] is not None


def test_backtest_always_lags_execution(bt):
    """A signal from a bar's close cannot be filled at that close. The API must not
    be able to serve a result that pretends otherwise."""
    assert bt["execution_lag"] >= 1


def test_backtest_equity_is_out_of_sample_only(bt):
    """Reported P&L must start no earlier than the first test fold."""
    assert bt["oos_start"] == bt["folds"][0]["test_start"]
    assert bt["equity"][0]["timestamp"] >= bt["folds"][0]["test_start"]


def test_backtest_folds_are_chronological_and_purged(bt):
    for a, b in zip(bt["folds"][:-1], bt["folds"][1:], strict=True):
        assert a["test_end"] < b["test_start"]
    assert all(f["train_end"] < f["test_start"] for f in bt["folds"])


def test_backtest_reports_the_costs_it_charged(client):
    body = client.get(
        "/api/backtest",
        params={"strategy": "sma_crossover", "n_splits": 3, "fee_bps": 25, "slippage_bps": 15},
    ).json()
    assert body["fee_bps"] == 25
    assert body["slippage_bps"] == 15


def test_higher_costs_reduce_reported_return(client):
    cheap, dear = (
        client.get(
            "/api/backtest",
            params={"strategy": "sma_crossover", "n_splits": 3,
                    "fee_bps": fee, "slippage_bps": 0},
        ).json()
        for fee in (0, 60)
    )
    assert dear["stats"]["total_return"] < cheap["stats"]["total_return"]


def test_second_request_is_served_from_cache(client):
    params = {"strategy": "sma_crossover", "n_splits": 4, "fee_bps": 7, "slippage_bps": 3}
    first = client.get("/api/backtest", params=params).json()
    second = client.get("/api/backtest", params=params).json()
    assert first["cached"] is False
    assert second["cached"] is True
    assert first["computed_at"] == second["computed_at"]
    assert first["stats"] == second["stats"]


def test_costs_are_part_of_the_cache_key(client):
    """Two cost models must not collide, or the API silently serves the wrong number."""
    a = client.get(
        "/api/backtest", params={"strategy": "sma_crossover", "fee_bps": 1, "n_splits": 3}
    ).json()
    b = client.get(
        "/api/backtest", params={"strategy": "sma_crossover", "fee_bps": 90, "n_splits": 3}
    ).json()
    assert a["stats"]["total_return"] != b["stats"]["total_return"]


def test_backtest_rejects_out_of_range_parameters(client):
    assert client.get("/api/backtest", params={"n_splits": 1}).status_code == 422
    assert client.get("/api/backtest", params={"n_splits": 50}).status_code == 422
    assert client.get("/api/backtest", params={"fee_bps": -1}).status_code == 422


# --- diagnostics ----------------------------------------------------------


def test_honest_strategy_passes_diagnostics(client):
    body = client.get("/api/diagnostics", params={"strategy": "rf_direction"}).json()
    assert body["passed"] is True


def test_leaky_strategy_fails_diagnostics_through_the_api(client):
    """The library's central finding must survive the trip over HTTP."""
    body = client.get("/api/diagnostics", params={"strategy": "rf_leaky_demo"}).json()
    assert body["passed"] is False
    checks = {f["check"] for f in body["findings"] if f["severity"] == "critical"}
    assert "contemporaneous_label" in checks


def test_backtest_carries_the_leak_flag(client):
    body = client.get(
        "/api/backtest", params={"strategy": "rf_leaky_demo", "n_splits": 3}
    ).json()
    assert body["leakage"]["passed"] is False
    # High accuracy and a leak flag arrive together, so a client cannot show one
    # without the other.
    assert body["oos_accuracy"] > 0.8


# --- comparison -----------------------------------------------------------


def test_compare_includes_buy_and_hold_and_sorts_by_sharpe(client):
    body = client.get(
        "/api/compare",
        params={"strategies": "sma_crossover,rf_direction", "n_splits": 3},
    ).json()
    names = [r["strategy"] for r in body["rows"]]
    assert "buy_and_hold" in names
    sharpes = [r["sharpe"] for r in body["rows"]]
    assert sharpes == sorted(sharpes, reverse=True)


def test_compare_marks_leaky_rows(client):
    body = client.get(
        "/api/compare", params={"strategies": "rf_leaky_demo,sma_crossover", "n_splits": 3}
    ).json()
    rows = {r["strategy"]: r for r in body["rows"]}
    assert rows["rf_leaky_demo"]["leakage_flagged"] is True
    assert rows["sma_crossover"]["leakage_flagged"] is False


def test_compare_reuses_the_backtest_cache(client):
    """A comparison row and a detail view must not each pay for the same fit."""
    params = {"strategy": "sma_crossover", "n_splits": 5, "fee_bps": 12, "slippage_bps": 4}
    client.get("/api/compare", params={"strategies": "sma_crossover", "n_splits": 5,
                                      "fee_bps": 12, "slippage_bps": 4})
    detail = client.get("/api/backtest", params=params).json()
    assert detail["cached"] is True


# --- JSON safety ----------------------------------------------------------


@pytest.mark.parametrize(
    "path,params",
    [
        ("/api/backtest", {"strategy": "rf_direction", "n_splits": 3}),
        ("/api/backtest", {"strategy": "rf_leaky_demo", "n_splits": 3}),
        ("/api/compare", {"strategies": "rf_direction,sma_crossover", "n_splits": 3}),
        ("/api/signal", {"strategy": "rf_direction"}),
        ("/api/candles", {"limit": 100}),
    ],
)
def test_no_nan_in_json_anywhere(client, path, params):
    """`NaN` is not valid JSON and `JSON.parse` rejects it.

    Sharpe is undefined for a constant return series and ROC-AUC for a single-class
    fold, so these tokens appear naturally unless every float is sanitised. A strict
    reparse is the only check that actually proves it.
    """
    raw = client.get(path, params=params).text
    for token in ("NaN", "Infinity", "-Infinity"):
        assert token not in raw, f"{path} emitted {token}"
    json.loads(raw)  # strict: raises on the non-standard tokens


# --- provenance -----------------------------------------------------------


def test_datasource_reports_where_the_numbers_came_from(client):
    body = client.get("/api/datasource").json()
    assert body["product"] == "BTC-USD"
    assert body["interval"] == "1d"
    assert body["bars"] > 250
    assert body["first_bar"] < body["last_bar"]
    assert body["attribution"]


def test_datasource_admits_when_the_bars_are_synthetic(client):
    """The test suite runs on generated bars, and the API has to say so.

    A dashboard presenting synthetic data as though it were Bitcoin is worse than one
    showing nothing, so this flag is what lets the UI put a banner up.
    """
    body = client.get("/api/datasource").json()
    assert body["is_synthetic"] is True
    assert "not real prices" in body["attribution"]


def test_datasource_rejects_a_product_that_is_not_served(client):
    assert client.get("/api/datasource", params={"product": "DOGE-USD"}).status_code == 400
