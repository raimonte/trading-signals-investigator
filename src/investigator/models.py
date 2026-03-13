from datetime import datetime
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class MarketRegime(str, Enum):
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    SIDEWAYS = "sideways"
    HIGH_VOLATILITY = "high_volatility"


class Signal(BaseModel):
    signal_id: str
    timestamp: datetime
    symbol: str
    side: Side
    target_price: Decimal
    confidence: float


class TradeRecord(BaseModel):
    signal_id: str
    timestamp: datetime
    symbol: str
    side: Side
    entry_price: Decimal
    exit_price: Decimal
    quantity: Decimal
    pnl: Decimal
    latency_us: int


class StrategyResult(BaseModel):
    name: str
    total_trades: int
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    total_pnl: Decimal
    win_rate: float
    profit_factor: float


class ReconciliationResult(BaseModel):
    total_signals: int
    matched_signals: int
    missing_in_live: int
    avg_pnl_diff: float
    avg_slippage_bps: float
    pnl_correlation: float
    worst_signals: list[dict]
