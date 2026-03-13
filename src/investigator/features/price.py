import polars as pl
import numpy as np


def returns(prices: pl.Series) -> pl.Series:
    return prices.pct_change()


def log_returns(prices: pl.Series) -> pl.Series:
    return prices.log().diff()


def sma(prices: pl.Series, window: int = 20) -> pl.Series:
    return prices.rolling_mean(window)


def ema(prices: pl.Series, span: int = 20) -> pl.Series:
    alpha = 2.0 / (span + 1)
    values = prices.to_numpy().astype(float)
    result = np.empty_like(values)
    result[0] = values[0]
    for i in range(1, len(values)):
        if np.isnan(values[i]):
            result[i] = result[i - 1]
        else:
            result[i] = alpha * values[i] + (1 - alpha) * result[i - 1]
    return pl.Series(result)


def volatility(prices: pl.Series, window: int = 20) -> pl.Series:
    return prices.pct_change().rolling_std(window)


def compute_price_features(df: pl.DataFrame, close_col: str = "close") -> pl.DataFrame:
    close = df[close_col]
    return df.with_columns(
        returns(close).alias("return_1"),
        log_returns(close).alias("log_return_1"),
        sma(close, 20).alias("sma_20"),
        sma(close, 50).alias("sma_50"),
        ema(close, 20).alias("ema_20"),
        volatility(close, 20).alias("volatility_20"),
    )
