import polars as pl


def find_data_gaps(df: pl.DataFrame, max_gap_ms: int = 5000) -> pl.DataFrame:
    return (
        df.sort("timestamp")
        .with_columns(
            pl.col("timestamp").diff().dt.total_milliseconds().alias("gap_ms")
        )
        .filter(pl.col("gap_ms") > max_gap_ms)
        .select("timestamp", "gap_ms")
    )


def gap_impact_on_pnl(
    trades: pl.DataFrame,
    gaps: pl.DataFrame,
    window_ms: int = 60_000,
) -> pl.DataFrame:
    results = []
    for gap_row in gaps.iter_rows(named=True):
        gap_time = gap_row["timestamp"]
        near_trades = trades.filter(
            (pl.col("timestamp") >= gap_time)
            & (pl.col("timestamp") <= gap_time + pl.duration(milliseconds=window_ms))
        )
        if near_trades.height > 0:
            results.append({
                "gap_timestamp": gap_time,
                "gap_ms": gap_row["gap_ms"],
                "trades_after_gap": near_trades.height,
                "avg_pnl_after_gap": float(near_trades["pnl"].mean()),
                "total_pnl_after_gap": float(near_trades["pnl"].sum()),
            })

    if not results:
        return pl.DataFrame(schema={
            "gap_timestamp": pl.Datetime,
            "gap_ms": pl.Float64,
            "trades_after_gap": pl.Int64,
            "avg_pnl_after_gap": pl.Float64,
            "total_pnl_after_gap": pl.Float64,
        })

    return pl.DataFrame(results)
