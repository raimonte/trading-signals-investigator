from decimal import Decimal
from enum import Enum


class SlippageModel(str, Enum):
    NONE = "none"
    FIXED_BPS = "fixed_bps"
    VOLUME_DEPENDENT = "volume_dependent"


class SlippageCalculator:
    def __init__(
        self,
        model: SlippageModel = SlippageModel.NONE,
        fixed_bps: float = 1.0,
    ):
        self.model = model
        self.fixed_bps = fixed_bps

    def apply(self, price: Decimal, side: str, volume: Decimal = Decimal(0)) -> Decimal:
        if self.model == SlippageModel.NONE:
            return price

        if self.model == SlippageModel.FIXED_BPS:
            adjustment = price * Decimal(str(self.fixed_bps)) / Decimal("10000")
            if side == "buy":
                return price + adjustment
            return price - adjustment

        if self.model == SlippageModel.VOLUME_DEPENDENT:
            impact = Decimal(str(float(volume) * 0.0001))
            adjustment = price * impact / Decimal("10000")
            if side == "buy":
                return price + adjustment
            return price - adjustment

        return price
