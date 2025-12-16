"""
SOFR Event-Driven Relative Value Framework

A quantitative framework to detect market overreaction and relative value
dislocations in SOFR (STIR) futures around macro events (NFP, CPI, FOMC).
"""

from src.sofr_rv.models import SOFRContract, SOFRCurve, MacroEvent, EventType
from src.sofr_rv.rv_objects import (
    calendar_spread,
    butterfly,
    basis_vs_fair_value,
)
from src.sofr_rv.event_analysis import (
    compute_event_move,
    compute_zscore,
    EventMoveResult,
)
from src.sofr_rv.curve_factors import (
    compute_level,
    compute_slope,
    compute_curvature,
    CurveFactors,
    factor_regression,
)
from src.sofr_rv.reversal import (
    compute_reversal,
    reversal_regression,
    ReversalResult,
)
from src.sofr_rv.signals import (
    OverreactionSignal,
    generate_signals,
    compute_position_size,
)
from src.sofr_rv.backtest import (
    BacktestEngine,
    BacktestResult,
)

__version__ = "0.1.0"
__all__ = [
    # Models
    "SOFRContract",
    "SOFRCurve",
    "MacroEvent",
    "EventType",
    # RV Objects
    "calendar_spread",
    "butterfly",
    "basis_vs_fair_value",
    # Event Analysis
    "compute_event_move",
    "compute_zscore",
    "EventMoveResult",
    # Curve Factors
    "compute_level",
    "compute_slope",
    "compute_curvature",
    "CurveFactors",
    "factor_regression",
    # Reversal
    "compute_reversal",
    "reversal_regression",
    "ReversalResult",
    # Signals
    "OverreactionSignal",
    "generate_signals",
    "compute_position_size",
    # Backtest
    "BacktestEngine",
    "BacktestResult",
]
