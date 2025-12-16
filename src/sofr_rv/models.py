"""
Core data models for SOFR Event-Driven RV Framework.

Defines the fundamental data structures:
- SOFRContract: Single SOFR futures contract
- SOFRCurve: Strip of SOFR contracts at a point in time
- MacroEvent: Economic event definition (NFP, CPI, FOMC)
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


class EventType(Enum):
    """Types of macro events that drive SOFR market moves."""
    NFP = "NFP"           # Non-Farm Payrolls
    CPI = "CPI"           # Consumer Price Index
    FOMC = "FOMC"         # Federal Open Market Committee
    GDP = "GDP"           # Gross Domestic Product
    PCE = "PCE"           # Personal Consumption Expenditures
    ISM = "ISM"           # ISM Manufacturing
    CLAIMS = "CLAIMS"     # Initial Jobless Claims
    OTHER = "OTHER"


@dataclass
class SOFRContract:
    """
    Represents a single SOFR (SR3) futures contract.
    
    Attributes:
        ticker: Contract identifier (e.g., "SFRZ24" for Dec 2024)
        expiry: Contract expiration date
        price: Futures price (e.g., 95.50)
        timestamp: Time of price observation
        dv01: Dollar value of 1bp move (default ~$25 per contract)
    """
    ticker: str
    expiry: datetime
    price: float
    timestamp: datetime
    dv01: float = 25.0  # Standard DV01 for 3M SOFR futures
    
    @property
    def implied_rate(self) -> float:
        """
        Convert futures price to implied rate.
        r = 100 - P
        """
        return 100.0 - self.price
    
    @property
    def implied_rate_bps(self) -> float:
        """Implied rate in basis points."""
        return self.implied_rate * 100
    
    def __repr__(self) -> str:
        return f"SOFRContract({self.ticker}, P={self.price:.4f}, r={self.implied_rate:.4f}%)"


@dataclass
class SOFRCurve:
    """
    A strip of SOFR contracts at a specific point in time.
    
    Provides methods to access contracts by index or ticker,
    and to compute curve-wide metrics.
    
    Attributes:
        contracts: List of SOFRContract objects (sorted by expiry)
        timestamp: Observation time for the curve
    """
    contracts: List[SOFRContract]
    timestamp: datetime
    
    def __post_init__(self):
        # Sort contracts by expiry
        self.contracts = sorted(self.contracts, key=lambda c: c.expiry)
        self._ticker_map: Dict[str, int] = {
            c.ticker: i for i, c in enumerate(self.contracts)
        }
    
    def __len__(self) -> int:
        return len(self.contracts)
    
    def __getitem__(self, key) -> SOFRContract:
        if isinstance(key, int):
            return self.contracts[key]
        elif isinstance(key, str):
            return self.contracts[self._ticker_map[key]]
        else:
            raise KeyError(f"Invalid key type: {type(key)}")
    
    @property
    def tickers(self) -> List[str]:
        """List of contract tickers in expiry order."""
        return [c.ticker for c in self.contracts]
    
    @property
    def prices(self) -> np.ndarray:
        """Array of futures prices."""
        return np.array([c.price for c in self.contracts])
    
    @property
    def implied_rates(self) -> np.ndarray:
        """Array of implied rates (100 - price)."""
        return np.array([c.implied_rate for c in self.contracts])
    
    @property
    def expiries(self) -> List[datetime]:
        """List of expiry dates."""
        return [c.expiry for c in self.contracts]
    
    def get_rate(self, index: int) -> float:
        """Get implied rate for contract at given index."""
        return self.contracts[index].implied_rate
    
    def subset(self, start_idx: int, end_idx: int) -> "SOFRCurve":
        """Return a subset of the curve."""
        return SOFRCurve(
            contracts=self.contracts[start_idx:end_idx],
            timestamp=self.timestamp
        )
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert curve to pandas DataFrame."""
        return pd.DataFrame({
            "ticker": [c.ticker for c in self.contracts],
            "expiry": [c.expiry for c in self.contracts],
            "price": self.prices,
            "implied_rate": self.implied_rates,
            "dv01": [c.dv01 for c in self.contracts],
        })
    
    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, timestamp: datetime) -> "SOFRCurve":
        """Create SOFRCurve from DataFrame."""
        contracts = [
            SOFRContract(
                ticker=row["ticker"],
                expiry=pd.to_datetime(row["expiry"]),
                price=row["price"],
                timestamp=timestamp,
                dv01=row.get("dv01", 25.0),
            )
            for _, row in df.iterrows()
        ]
        return cls(contracts=contracts, timestamp=timestamp)


@dataclass
class MacroEvent:
    """
    Represents a macro economic event.
    
    Attributes:
        event_type: Type of event (NFP, CPI, FOMC, etc.)
        event_date: Date of the event
        release_time: Exact release timestamp
        actual: Actual released value
        expected: Consensus expectation
        prior: Previous release value
        surprise: actual - expected (if available)
        curve_pre: SOFR curve just before announcement
        curve_post: SOFR curve just after announcement
    """
    event_type: EventType
    event_date: datetime
    release_time: Optional[datetime] = None
    actual: Optional[float] = None
    expected: Optional[float] = None
    prior: Optional[float] = None
    curve_pre: Optional[SOFRCurve] = None
    curve_post: Optional[SOFRCurve] = None
    
    @property
    def surprise(self) -> Optional[float]:
        """Economic surprise = actual - expected."""
        if self.actual is not None and self.expected is not None:
            return self.actual - self.expected
        return None
    
    @property
    def surprise_pct(self) -> Optional[float]:
        """Surprise as percentage of expected."""
        if self.surprise is not None and self.expected and self.expected != 0:
            return self.surprise / abs(self.expected) * 100
        return None
    
    def has_curve_data(self) -> bool:
        """Check if both pre and post curves are available."""
        return self.curve_pre is not None and self.curve_post is not None
    
    def __repr__(self) -> str:
        return (
            f"MacroEvent({self.event_type.value}, {self.event_date.date()}, "
            f"surprise={self.surprise})"
        )


@dataclass
class EventWindow:
    """
    Defines the observation window around an event.
    
    Attributes:
        event: The macro event
        pre_time: Timestamp for pre-event observation
        post_time: Timestamp for post-event observation  
        horizon_days: List of forward horizons for reversal analysis
    """
    event: MacroEvent
    pre_time: datetime
    post_time: datetime
    horizon_days: List[int] = field(default_factory=lambda: [1, 2, 5])
    curves_at_horizons: Dict[int, SOFRCurve] = field(default_factory=dict)
    
    def add_horizon_curve(self, horizon: int, curve: SOFRCurve):
        """Add curve observation at a specific horizon."""
        self.curves_at_horizons[horizon] = curve


@dataclass 
class Position:
    """
    Represents a trading position.
    
    Attributes:
        ticker: Contract or spread identifier
        direction: +1 for long, -1 for short
        size: Number of contracts (or DV01 equivalent)
        entry_price: Entry price/level
        entry_time: Entry timestamp
        exit_price: Exit price (if closed)
        exit_time: Exit timestamp (if closed)
    """
    ticker: str
    direction: int  # +1 long, -1 short
    size: float
    entry_price: float
    entry_time: datetime
    exit_price: Optional[float] = None
    exit_time: Optional[datetime] = None
    
    @property
    def is_open(self) -> bool:
        """Check if position is still open."""
        return self.exit_price is None
    
    @property
    def pnl(self) -> Optional[float]:
        """Compute P&L if position is closed."""
        if self.exit_price is None:
            return None
        return self.direction * self.size * (self.exit_price - self.entry_price)
    
    def mark_to_market(self, current_price: float) -> float:
        """Compute unrealized P&L."""
        return self.direction * self.size * (current_price - self.entry_price)
