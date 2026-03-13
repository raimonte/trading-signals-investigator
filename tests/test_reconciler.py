import polars as pl

from investigator.investigation.reconciler import reconcile


def test_reconcile_identical_results():
    backtest = pl.DataFrame({
        "signal_id": ["s1", "s2", "s3"],
        "pnl": [100.0, -50.0, 200.0],
        "fill_price": [50000.0, 50100.0, 49900.0],
    })
    live = pl.DataFrame({
        "signal_id": ["s1", "s2", "s3"],
        "pnl": [100.0, -50.0, 200.0],
        "fill_price": [50000.0, 50100.0, 49900.0],
    })
    result = reconcile(backtest, live)
    assert result.total_signals == 3
    assert result.matched_signals == 3
    assert result.pnl_correlation > 0.99


def test_reconcile_with_slippage():
    backtest = pl.DataFrame({
        "signal_id": ["s1", "s2"],
        "pnl": [100.0, 200.0],
        "fill_price": [50000.0, 49900.0],
    })
    live = pl.DataFrame({
        "signal_id": ["s1", "s2"],
        "pnl": [80.0, 170.0],
        "fill_price": [50005.0, 49910.0],
    })
    result = reconcile(backtest, live)
    assert result.avg_pnl_diff < 0
    assert result.avg_slippage_bps > 0


def test_reconcile_missing_signals():
    backtest = pl.DataFrame({
        "signal_id": ["s1", "s2", "s3"],
        "pnl": [100.0, -50.0, 200.0],
        "fill_price": [50000.0, 50100.0, 49900.0],
    })
    live = pl.DataFrame({
        "signal_id": ["s1", "s3"],
        "pnl": [90.0, 180.0],
        "fill_price": [50002.0, 49905.0],
    })
    result = reconcile(backtest, live)
    assert result.missing_in_live == 1
    assert result.matched_signals == 2
