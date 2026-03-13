from datetime import datetime, timezone
from decimal import Decimal

from investigator.models import (
    Signal,
    TradeRecord,
    StrategyResult,
    ReconciliationResult,
    Side,
    MarketRegime,
)


def test_signal_creation():
    signal = Signal(
        signal_id="s1",
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        symbol="BTCUSDT",
        side=Side.BUY,
        target_price=Decimal("50000"),
        confidence=0.85,
    )
    assert signal.side == Side.BUY
    assert signal.confidence == 0.85


def test_trade_record_creation():
    trade = TradeRecord(
        signal_id="s1",
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        symbol="BTCUSDT",
        side=Side.BUY,
        entry_price=Decimal("50000"),
        exit_price=Decimal("50100"),
        quantity=Decimal("0.1"),
        pnl=Decimal("10"),
        latency_us=150,
    )
    assert trade.pnl == Decimal("10")
    assert trade.latency_us == 150


def test_strategy_result_creation():
    result = StrategyResult(
        name="test",
        total_trades=100,
        sharpe_ratio=1.5,
        sortino_ratio=2.0,
        max_drawdown=-0.1,
        total_pnl=Decimal("5000"),
        win_rate=0.55,
        profit_factor=1.8,
    )
    assert result.sharpe_ratio == 1.5


def test_market_regime_values():
    assert MarketRegime.TRENDING_UP.value == "trending_up"
    assert MarketRegime.SIDEWAYS.value == "sideways"


def test_reconciliation_result():
    result = ReconciliationResult(
        total_signals=100,
        matched_signals=95,
        missing_in_live=5,
        avg_pnl_diff=-10.5,
        avg_slippage_bps=2.3,
        pnl_correlation=0.95,
        worst_signals=[],
    )
    assert result.missing_in_live == 5
