import polars as pl

from investigator.models import MarketRegime


def detect_regime(
    prices: pl.DataFrame,
    window: int = 50,
    volatility_threshold: float = 0.03,
    trend_threshold: float = 0.001,
) -> pl.DataFrame:
    df = prices.with_columns(
        pl.col("close").rolling_mean(window).alias("sma"),
        pl.col("close").pct_change().rolling_std(window).alias("vol"),
    )

    df = df.with_columns(
        (pl.col("sma") - pl.col("sma").shift(1)).alias("sma_slope"),
    )

    df = df.with_columns(
        pl.when(pl.col("vol") > volatility_threshold)
        .then(pl.lit(MarketRegime.HIGH_VOLATILITY.value))
        .when(pl.col("sma_slope") > trend_threshold)
        .then(pl.lit(MarketRegime.TRENDING_UP.value))
        .when(pl.col("sma_slope") < -trend_threshold)
        .then(pl.lit(MarketRegime.TRENDING_DOWN.value))
        .otherwise(pl.lit(MarketRegime.SIDEWAYS.value))
        .alias("regime")
    )

    return df.drop("sma", "vol", "sma_slope")
