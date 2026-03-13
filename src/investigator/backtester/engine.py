from decimal import Decimal

import polars as pl
from pydantic import BaseModel

from investigator.backtester.metrics import (
    sharpe_ratio,
    sortino_ratio,
    max_drawdown,
    win_rate,
    profit_factor,
)
from investigator.backtester.slippage import SlippageModel, SlippageCalculator
from investigator.models import StrategyResult


class BacktestConfig(BaseModel):
    initial_capital: float = 100_000.0
    slippage_model: SlippageModel = SlippageModel.NONE
    slippage_bps: float = 1.0
    latency_us: int = 0


class BacktestEngine:
    def __init__(self, config: BacktestConfig):
        self.config = config
        self.slippage = SlippageCalculator(
            model=config.slippage_model,
            fixed_bps=config.slippage_bps,
        )

    def run(self, prices: pl.DataFrame, signals: pl.DataFrame) -> StrategyResult:
        if signals.height == 0:
            return self.empty_result()

        trades = self.execute_signals(prices, signals)
        if not trades:
            return self.empty_result()

        return self.compute_result(trades)

    def execute_signals(
        self, prices: pl.DataFrame, signals: pl.DataFrame,
    ) -> list[dict]:
        trades = []
        price_map = self.build_price_map(prices)

        for row in signals.iter_rows(named=True):
            signal_ts = row["timestamp"]
            side = row["side"]
            symbol = row.get("symbol", "UNKNOWN")

            entry_price = self.find_price_at(price_map, signal_ts)
            if entry_price is None:
                continue

            exit_price = self.find_next_price(price_map, signal_ts)
            if exit_price is None:
                continue

            entry_with_slippage = self.slippage.apply(
                Decimal(str(entry_price)), side, Decimal("1"),
            )
            pnl = self.calculate_pnl(entry_with_slippage, Decimal(str(exit_price)), side)
            trades.append({
                "signal_id": row.get("signal_id", ""),
                "symbol": symbol,
                "side": side,
                "entry_price": float(entry_with_slippage),
                "exit_price": exit_price,
                "pnl": float(pnl),
            })

        return trades

    def compute_result(self, trades: list[dict]) -> StrategyResult:
        pnls = pl.Series([t["pnl"] for t in trades])
        equity = pl.Series([self.config.initial_capital]).extend(
            pnls.cum_sum() + self.config.initial_capital
        )
        returns = pnls / self.config.initial_capital

        return StrategyResult(
            name="backtest",
            total_trades=len(trades),
            sharpe_ratio=sharpe_ratio(returns),
            sortino_ratio=sortino_ratio(returns),
            max_drawdown=max_drawdown(equity),
            total_pnl=Decimal(str(round(float(pnls.sum()), 2))),
            win_rate=win_rate(pnls),
            profit_factor=profit_factor(pnls),
        )

    def empty_result(self) -> StrategyResult:
        return StrategyResult(
            name="backtest",
            total_trades=0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            max_drawdown=0.0,
            total_pnl=Decimal("0"),
            win_rate=0.0,
            profit_factor=0.0,
        )

    @staticmethod
    def build_price_map(prices: pl.DataFrame) -> dict:
        return {
            row["timestamp"]: row["close"]
            for row in prices.sort("timestamp").iter_rows(named=True)
        }

    @staticmethod
    def find_price_at(price_map: dict, timestamp) -> float | None:
        if timestamp in price_map:
            return price_map[timestamp]
        timestamps = sorted(price_map.keys())
        for ts in timestamps:
            if ts >= timestamp:
                return price_map[ts]
        return None

    @staticmethod
    def find_next_price(price_map: dict, timestamp) -> float | None:
        timestamps = sorted(price_map.keys())
        found_current = False
        for ts in timestamps:
            if ts >= timestamp:
                if found_current:
                    return price_map[ts]
                found_current = True
        return None

    @staticmethod
    def calculate_pnl(entry: Decimal, exit_price: Decimal, side: str) -> Decimal:
        if side == "buy":
            return exit_price - entry
        return entry - exit_price
