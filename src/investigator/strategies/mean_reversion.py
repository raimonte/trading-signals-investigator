import polars as pl

from investigator.strategies.base import BaseStrategy


class MeanReversionStrategy(BaseStrategy):
    def __init__(self, window: int = 20, num_std: float = 2.0):
        self.window = window
        self.num_std = num_std

    def generate_signals(self, prices: pl.DataFrame) -> pl.DataFrame:
        df = prices.with_columns(
            pl.col("close").rolling_mean(self.window).alias("sma"),
            pl.col("close").rolling_std(self.window).alias("std"),
        )

        df = df.with_columns(
            (pl.col("sma") - pl.col("std") * self.num_std).alias("lower_band"),
            (pl.col("sma") + pl.col("std") * self.num_std).alias("upper_band"),
        )

        signals = df.with_columns(
            pl.when(pl.col("close") < pl.col("lower_band"))
            .then(pl.lit("buy"))
            .when(pl.col("close") > pl.col("upper_band"))
            .then(pl.lit("sell"))
            .otherwise(pl.lit(None))
            .alias("side")
        ).filter(pl.col("side").is_not_null())

        return signals.with_columns(
            pl.arange(0, signals.height).cast(pl.Utf8).alias("signal_id"),
            pl.col("close").alias("target_price"),
        ).select("signal_id", "timestamp", "side", "target_price")
