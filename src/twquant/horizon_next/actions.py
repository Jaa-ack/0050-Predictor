"""Company-action reference-price transformations, separate from settlement prices."""

from dataclasses import dataclass
from datetime import date
from math import isfinite


@dataclass(frozen=True)
class Action:
    kind: str
    ticker: str
    effective_date: str
    cash: float = 0.
    bonus: float = 0.
    subscription_ratio: float = 0.
    subscription_price: float = 0.
    exchange_ratio: float = 1.
    event_id: str = ''
    sequence: int = 0

    def coefficients(self):
        date.fromisoformat(self.effective_date)
        numbers = (self.cash, self.bonus, self.subscription_ratio, self.subscription_price, self.exchange_ratio)
        if not all(isfinite(x) and x >= 0 for x in numbers) or self.exchange_ratio == 0:
            raise ValueError('Invalid corporate-action terms')
        if self.kind not in {'cash', 'bonus', 'rights', 'dividend', 'reduction'}:
            raise ValueError('Unsupported corporate-action kind')
        if self.kind != 'reduction' and self.exchange_ratio != 1:
            raise ValueError('Exchange ratio requires a reduction')
        if self.subscription_ratio and not self.subscription_price:
            raise ValueError('Missing subscription price')
        denominator = self.exchange_ratio * (1 + self.bonus + self.subscription_ratio)
        # An offering accompanying a reduction applies after the exchange.
        paid_in = self.subscription_price * self.subscription_ratio * self.exchange_ratio
        return 1 / denominator, (paid_in - self.cash) / denominator


def hurdle(actions, ticker, anchor, target):
    """Compose only the supplied, as-of-known actions in (anchor, target]."""
    applicable = sorted((x for x in actions if x.ticker == ticker and anchor < x.effective_date <= target),
                        key=lambda x: (x.effective_date, x.sequence))
    a, b = 1., 0.
    seen = set()
    for action in applicable:
        key = (action.effective_date, action.sequence)
        if key in seen:
            raise ValueError('Concurrent actions require unique announced sequence or combined terms')
        seen.add(key)
        scale, shift = action.coefficients()
        a, b = scale * a, scale * b + shift
    return a, b


def economic_return(opening, close, a, b):
    # Use the same denominator for the target and hurdle, including flat raw prices.
    return (opening - b) / (a * close) - 1, (close - b) / (a * close) - 1
