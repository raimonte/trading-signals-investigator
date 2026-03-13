import polars as pl


def analyze_latency_impact(
    trades: pl.DataFrame,
    latency_buckets: list[int] | None = None,
) -> pl.DataFrame:
    if latency_buckets is None:
        latency_buckets = [0, 100, 500, 1000, 5000, 10000, 50000]

    labels = []
    for i in range(len(latency_buckets) - 1):
        labels.append(f"{latency_buckets[i]}-{latency_buckets[i + 1]}us")
    labels.append(f">{latency_buckets[-1]}us")

    trades = trades.with_columns(
        pl.col("latency_us")
        .cut(latency_buckets)
        .alias("latency_bucket")
    )

    return (
        trades.group_by("latency_bucket")
        .agg(
            pl.col("pnl").mean().alias("avg_pnl"),
            pl.col("pnl").sum().alias("total_pnl"),
            pl.col("pnl").count().alias("trade_count"),
            (pl.col("pnl") > 0).mean().alias("win_rate"),
        )
        .sort("latency_bucket")
    )
