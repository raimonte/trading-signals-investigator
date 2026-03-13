import abc

import polars as pl


class BaseStrategy(abc.ABC):
    @abc.abstractmethod
    def generate_signals(self, prices: pl.DataFrame) -> pl.DataFrame:
        ...
