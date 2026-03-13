import polars as pl

from investigator.strategies.base import BaseStrategy


class MomentumStrategy(BaseStrategy):
    def __init__(self, short_window: int = 10, long_window: int = 30):
        self.short_window = short_window
        self.long_window = long_window

    def generate_signals(self, prices: pl.DataFrame) -> pl.DataFrame:
        df = prices.with_columns(
            pl.col("close").rolling_mean(self.short_window).alias("short_sma"),
            pl.col("close").rolling_mean(self.long_window).alias("long_sma"),
        )

        df = df.with_columns(
            (pl.col("short_sma") > pl.col("long_sma")).alias("is_above"),
        )

        df = df.with_columns(
            pl.col("is_above").shift(1).alias("was_above"),
        )

        signals = df.with_columns(
            pl.when(pl.col("is_above") & ~pl.col("was_above"))
            .then(pl.lit("buy"))
            .when(~pl.col("is_above") & pl.col("was_above"))
            .then(pl.lit("sell"))
            .otherwise(pl.lit(None))
            .alias("side")
        ).filter(pl.col("side").is_not_null())

        return signals.with_columns(
            pl.arange(0, signals.height).cast(pl.Utf8).alias("signal_id"),
            pl.col("close").alias("target_price"),
        ).select("signal_id", "timestamp", "side", "target_price")
