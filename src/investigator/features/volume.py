import polars as pl


def vwap(df: pl.DataFrame) -> pl.Series:
    return (df["close"] * df["volume"]).cum_sum() / df["volume"].cum_sum()


def relative_volume(volume: pl.Series, window: int = 20) -> pl.Series:
    avg = volume.rolling_mean(window)
    return volume / avg


def volume_momentum(volume: pl.Series, window: int = 10) -> pl.Series:
    return volume.pct_change(window)


def compute_volume_features(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        vwap(df).alias("vwap"),
        relative_volume(df["volume"], 20).alias("relative_volume"),
        volume_momentum(df["volume"], 10).alias("volume_momentum"),
    )
