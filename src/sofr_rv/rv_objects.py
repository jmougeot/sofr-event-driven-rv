"""
Relative Value Objects for SOFR Futures.

Implements the tradeable RV structures:
- Calendar Spread: S_i = r_{i+1} - r_i
- Butterfly: F_i = r_i - (r_{i-1} + r_{i+1})/2
- Basis vs Fair Value: B_i = r_i - r^FV_i

These are the primary objects for detecting dislocations,
NOT the outright rate level.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.sofr_rv.models import SOFRCurve


@dataclass
class CalendarSpread:
    """
    Calendar spread between two adjacent contracts.
    
    S_i = r_{i+1} - r_i
    
    Positive spread = curve is upward sloping (paying higher rate forward)
    Negative spread = curve is inverted
    """
    front_ticker: str
    back_ticker: str
    front_rate: float
    back_rate: float
    timestamp: datetime
    
    @property
    def spread(self) -> float:
        """Spread value in rate terms."""
        return self.back_rate - self.front_rate
    
    @property
    def spread_bps(self) -> float:
        """Spread in basis points."""
        return self.spread * 100
    
    @property
    def ticker(self) -> str:
        """Spread identifier."""
        return f"{self.front_ticker}/{self.back_ticker}"
    
    def __repr__(self) -> str:
        return f"CalSpread({self.ticker}: {self.spread_bps:.2f}bp)"


@dataclass
class Butterfly:
    """
    Butterfly spread (curvature trade) using three consecutive contracts.
    
    F_i = r_i - (r_{i-1} + r_{i+1})/2
    
    Positive fly = belly is cheap relative to wings (curve is convex)
    Negative fly = belly is rich relative to wings (curve is concave)
    """
    wing1_ticker: str
    body_ticker: str
    wing2_ticker: str
    wing1_rate: float
    body_rate: float
    wing2_rate: float
    timestamp: datetime
    
    @property
    def butterfly(self) -> float:
        """Butterfly value in rate terms."""
        return self.body_rate - (self.wing1_rate + self.wing2_rate) / 2
    
    @property
    def butterfly_bps(self) -> float:
        """Butterfly in basis points."""
        return self.butterfly * 100
    
    @property
    def ticker(self) -> str:
        """Butterfly identifier."""
        return f"{self.wing1_ticker}/{self.body_ticker}/{self.wing2_ticker}"
    
    def __repr__(self) -> str:
        return f"Fly({self.ticker}: {self.butterfly_bps:.2f}bp)"


@dataclass
class BasisTrade:
    """
    Basis trade vs fair value.
    
    B_i = r_i - r^FV_i
    
    Positive basis = futures cheap vs fair value (buy futures)
    Negative basis = futures rich vs fair value (sell futures)
    """
    ticker: str
    market_rate: float
    fair_value_rate: float
    timestamp: datetime
    fair_value_source: str = "OIS"  # Could be OIS, SR1 replication, etc.
    
    @property
    def basis(self) -> float:
        """Basis in rate terms."""
        return self.market_rate - self.fair_value_rate
    
    @property
    def basis_bps(self) -> float:
        """Basis in basis points."""
        return self.basis * 100
    
    def __repr__(self) -> str:
        return f"Basis({self.ticker}: {self.basis_bps:.2f}bp vs {self.fair_value_source})"


def calendar_spread(
    curve: SOFRCurve,
    front_idx: int,
    back_idx: Optional[int] = None
) -> CalendarSpread:
    """
    Compute calendar spread from a SOFR curve.
    
    Args:
        curve: SOFRCurve object
        front_idx: Index of front contract
        back_idx: Index of back contract (default: front_idx + 1)
    
    Returns:
        CalendarSpread object
    
    Example:
        >>> spread = calendar_spread(curve, 0)  # Spread between contracts 0 and 1
    """
    if back_idx is None:
        back_idx = front_idx + 1
    
    if back_idx >= len(curve):
        raise IndexError(f"back_idx {back_idx} out of range for curve with {len(curve)} contracts")
    
    front = curve[front_idx]
    back = curve[back_idx]
    
    return CalendarSpread(
        front_ticker=front.ticker,
        back_ticker=back.ticker,
        front_rate=front.implied_rate,
        back_rate=back.implied_rate,
        timestamp=curve.timestamp,
    )


def all_calendar_spreads(curve: SOFRCurve) -> List[CalendarSpread]:
    """
    Compute all consecutive calendar spreads in a curve.
    
    Args:
        curve: SOFRCurve object
    
    Returns:
        List of CalendarSpread objects
    """
    return [calendar_spread(curve, i) for i in range(len(curve) - 1)]


def butterfly(
    curve: SOFRCurve,
    body_idx: int,
    wing1_idx: Optional[int] = None,
    wing2_idx: Optional[int] = None
) -> Butterfly:
    """
    Compute butterfly spread from a SOFR curve.
    
    Args:
        curve: SOFRCurve object
        body_idx: Index of the body (middle) contract
        wing1_idx: Index of front wing (default: body_idx - 1)
        wing2_idx: Index of back wing (default: body_idx + 1)
    
    Returns:
        Butterfly object
    
    Example:
        >>> fly = butterfly(curve, 1)  # Butterfly using contracts 0, 1, 2
    """
    if wing1_idx is None:
        wing1_idx = body_idx - 1
    if wing2_idx is None:
        wing2_idx = body_idx + 1
    
    if wing1_idx < 0:
        raise IndexError(f"wing1_idx {wing1_idx} is negative")
    if wing2_idx >= len(curve):
        raise IndexError(f"wing2_idx {wing2_idx} out of range for curve with {len(curve)} contracts")
    
    wing1 = curve[wing1_idx]
    body = curve[body_idx]
    wing2 = curve[wing2_idx]
    
    return Butterfly(
        wing1_ticker=wing1.ticker,
        body_ticker=body.ticker,
        wing2_ticker=wing2.ticker,
        wing1_rate=wing1.implied_rate,
        body_rate=body.implied_rate,
        wing2_rate=wing2.implied_rate,
        timestamp=curve.timestamp,
    )


def all_butterflies(curve: SOFRCurve) -> List[Butterfly]:
    """
    Compute all consecutive butterflies in a curve.
    
    Args:
        curve: SOFRCurve object
    
    Returns:
        List of Butterfly objects
    """
    return [butterfly(curve, i) for i in range(1, len(curve) - 1)]


def basis_vs_fair_value(
    curve: SOFRCurve,
    fair_values: Union[np.ndarray, List[float]],
    fair_value_source: str = "OIS"
) -> List[BasisTrade]:
    """
    Compute basis vs fair value for all contracts in curve.
    
    Args:
        curve: SOFRCurve object
        fair_values: Array of fair value rates (same length as curve)
        fair_value_source: Description of fair value source
    
    Returns:
        List of BasisTrade objects
    """
    fair_values = np.asarray(fair_values)
    
    if len(fair_values) != len(curve):
        raise ValueError(
            f"fair_values length {len(fair_values)} doesn't match curve length {len(curve)}"
        )
    
    return [
        BasisTrade(
            ticker=contract.ticker,
            market_rate=contract.implied_rate,
            fair_value_rate=fv,
            timestamp=curve.timestamp,
            fair_value_source=fair_value_source,
        )
        for contract, fv in zip(curve.contracts, fair_values)
    ]


def compute_spread_move(
    spread_pre: CalendarSpread,
    spread_post: CalendarSpread
) -> float:
    """
    Compute the change in a calendar spread.
    
    Args:
        spread_pre: Spread before event
        spread_post: Spread after event
    
    Returns:
        Change in spread (in rate terms)
    """
    return spread_post.spread - spread_pre.spread


def compute_butterfly_move(
    fly_pre: Butterfly,
    fly_post: Butterfly
) -> float:
    """
    Compute the change in a butterfly.
    
    Args:
        fly_pre: Butterfly before event
        fly_post: Butterfly after event
    
    Returns:
        Change in butterfly (in rate terms)
    """
    return fly_post.butterfly - fly_pre.butterfly


def spreads_to_dataframe(spreads: List[CalendarSpread]) -> pd.DataFrame:
    """Convert list of spreads to DataFrame."""
    return pd.DataFrame({
        "ticker": [s.ticker for s in spreads],
        "front_ticker": [s.front_ticker for s in spreads],
        "back_ticker": [s.back_ticker for s in spreads],
        "spread_bps": [s.spread_bps for s in spreads],
        "timestamp": [s.timestamp for s in spreads],
    })


def butterflies_to_dataframe(flies: List[Butterfly]) -> pd.DataFrame:
    """Convert list of butterflies to DataFrame."""
    return pd.DataFrame({
        "ticker": [f.ticker for f in flies],
        "wing1_ticker": [f.wing1_ticker for f in flies],
        "body_ticker": [f.body_ticker for f in flies],
        "wing2_ticker": [f.wing2_ticker for f in flies],
        "butterfly_bps": [f.butterfly_bps for f in flies],
        "timestamp": [f.timestamp for f in flies],
    })


# Type alias for any RV object
RVObject = Union[CalendarSpread, Butterfly, BasisTrade]


def get_rv_value(rv_obj: RVObject) -> float:
    """
    Extract the value from any RV object.
    
    Args:
        rv_obj: Any RV object (CalendarSpread, Butterfly, or BasisTrade)
    
    Returns:
        The value in rate terms
    """
    if isinstance(rv_obj, CalendarSpread):
        return rv_obj.spread
    elif isinstance(rv_obj, Butterfly):
        return rv_obj.butterfly
    elif isinstance(rv_obj, BasisTrade):
        return rv_obj.basis
    else:
        raise TypeError(f"Unknown RV object type: {type(rv_obj)}")
