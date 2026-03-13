import polars as pl

from investigator.models import ReconciliationResult


def reconcile(
    backtest: pl.DataFrame,
    live: pl.DataFrame,
) -> ReconciliationResult:
    total = backtest.height
    merged = backtest.join(live, on="signal_id", suffix="_live")
    matched = merged.height
    missing = total - matched

    if matched == 0:
        return ReconciliationResult(
            total_signals=total,
            matched_signals=0,
            missing_in_live=missing,
            avg_pnl_diff=0.0,
            avg_slippage_bps=0.0,
            pnl_correlation=0.0,
            worst_signals=[],
        )

    merged = merged.with_columns(
        (pl.col("pnl_live") - pl.col("pnl")).alias("pnl_diff"),
        (
            (pl.col("fill_price_live") - pl.col("fill_price")).abs()
            / pl.col("fill_price")
            * 10000
        ).alias("slippage_bps"),
    )

    pnl_corr = merged.select(pl.corr("pnl", "pnl_live")).item()

    worst = (
        merged.sort("pnl_diff")
        .head(5)
        .select("signal_id", "pnl", "pnl_live", "pnl_diff", "slippage_bps")
        .to_dicts()
    )

    return ReconciliationResult(
        total_signals=total,
        matched_signals=matched,
        missing_in_live=missing,
        avg_pnl_diff=float(merged["pnl_diff"].mean()),
        avg_slippage_bps=float(merged["slippage_bps"].mean()),
        pnl_correlation=float(pnl_corr) if pnl_corr is not None else 0.0,
        worst_signals=worst,
    )
