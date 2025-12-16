"""
Event Analysis Module.

Implements the core event-driven analysis:
- Event move calculation: ΔX = X_post - X_pre
- Z-score computation with rolling volatility
- Statistical tests for abnormality
"""

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from src.sofr_rv.models import MacroEvent, SOFRCurve, EventType
from src.sofr_rv.rv_objects import (
    CalendarSpread,
    Butterfly,
    BasisTrade,
    RVObject,
    get_rv_value,
    calendar_spread,
    butterfly,
)


@dataclass
class EventMoveResult:
    """
    Result of event move analysis.
    
    Attributes:
        event: The macro event
        rv_ticker: Identifier of the RV object analyzed
        value_pre: RV value before event
        value_post: RV value after event
        delta: Event move (post - pre)
        delta_bps: Event move in basis points
        sigma: Conditional volatility estimate
        zscore: Volatility-normalized move
        percentile: Historical percentile of |move|
        is_abnormal: Whether move exceeds threshold
    """
    event: MacroEvent
    rv_ticker: str
    value_pre: float
    value_post: float
    delta: float
    delta_bps: float
    sigma: Optional[float] = None
    zscore: Optional[float] = None
    percentile: Optional[float] = None
    is_abnormal: bool = False
    abnormality_threshold: float = 2.0
    
    def __repr__(self) -> str:
        z_str = f", z={self.zscore:.2f}" if self.zscore else ""
        return f"EventMove({self.rv_ticker}: Δ={self.delta_bps:.2f}bp{z_str})"


def compute_event_move(
    rv_pre: RVObject,
    rv_post: RVObject,
    event: MacroEvent,
) -> EventMoveResult:
    """
    Compute the event move for an RV object.
    
    ΔX = X_post - X_pre
    
    Args:
        rv_pre: RV object before event
        rv_post: RV object after event
        event: The macro event
    
    Returns:
        EventMoveResult with the computed move
    """
    value_pre = get_rv_value(rv_pre)
    value_post = get_rv_value(rv_post)
    delta = value_post - value_pre
    
    return EventMoveResult(
        event=event,
        rv_ticker=rv_pre.ticker,
        value_pre=value_pre,
        value_post=value_post,
        delta=delta,
        delta_bps=delta * 100,
    )


def compute_zscore(
    event_move: EventMoveResult,
    historical_moves: np.ndarray,
    min_observations: int = 10,
) -> EventMoveResult:
    """
    Compute volatility-normalized z-score for an event move.
    
    z = ΔX / σ_ΔX
    
    Args:
        event_move: The EventMoveResult to analyze
        historical_moves: Array of historical event moves (same type)
        min_observations: Minimum number of observations for valid estimate
    
    Returns:
        Updated EventMoveResult with z-score
    """
    if len(historical_moves) < min_observations:
        return event_move
    
    # Compute conditional volatility (std of historical moves)
    sigma = np.std(historical_moves, ddof=1)
    
    if sigma < 1e-10:
        return event_move
    
    zscore = event_move.delta / sigma
    
    # Compute percentile of |move|
    abs_moves = np.abs(historical_moves)
    percentile = stats.percentileofscore(abs_moves, abs(event_move.delta))
    
    # Update result
    event_move.sigma = sigma
    event_move.zscore = zscore
    event_move.percentile = percentile
    event_move.is_abnormal = abs(zscore) >= event_move.abnormality_threshold
    
    return event_move


def compute_rolling_volatility(
    moves: np.ndarray,
    window: int = 20,
    min_periods: int = 10,
) -> np.ndarray:
    """
    Compute rolling volatility of moves.
    
    Args:
        moves: Array of historical moves
        window: Rolling window size
        min_periods: Minimum observations for valid estimate
    
    Returns:
        Array of rolling volatility estimates
    """
    series = pd.Series(moves)
    rolling_std = series.rolling(window=window, min_periods=min_periods).std()
    return rolling_std.values


def compute_event_zscore_series(
    moves: np.ndarray,
    window: int = 20,
    min_periods: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute z-scores for a series of event moves using rolling volatility.
    
    Args:
        moves: Array of event moves
        window: Rolling window for volatility
        min_periods: Minimum observations
    
    Returns:
        Tuple of (z-scores, volatilities)
    """
    # Use expanding window for first observations, then rolling
    series = pd.Series(moves)
    
    # Volatility estimated BEFORE each observation (to avoid look-ahead)
    rolling_std = series.shift(1).expanding(min_periods=min_periods).std()
    
    # After warmup, switch to rolling
    for i in range(window, len(series)):
        rolling_std.iloc[i] = series.iloc[i-window:i].std()
    
    zscores = moves / rolling_std.values
    
    return zscores, rolling_std.values


def analyze_event_significance(
    zscore: float,
    thresholds: List[float] = [1.0, 1.5, 2.0, 2.5, 3.0]
) -> str:
    """
    Categorize event significance based on z-score.
    
    Args:
        zscore: The z-score value
        thresholds: List of thresholds for categorization
    
    Returns:
        String description of significance level
    """
    abs_z = abs(zscore)
    
    if abs_z >= 3.0:
        return "EXTREME"
    elif abs_z >= 2.5:
        return "VERY_HIGH"
    elif abs_z >= 2.0:
        return "HIGH"
    elif abs_z >= 1.5:
        return "MODERATE"
    elif abs_z >= 1.0:
        return "MILD"
    else:
        return "NORMAL"


class EventAnalyzer:
    """
    Class for analyzing events across multiple RV objects.
    
    Maintains history of moves for z-score computation.
    """
    
    def __init__(
        self,
        volatility_window: int = 20,
        min_observations: int = 10,
        abnormality_threshold: float = 2.0,
    ):
        """
        Initialize EventAnalyzer.
        
        Args:
            volatility_window: Window for rolling volatility
            min_observations: Minimum observations for z-score
            abnormality_threshold: Z-score threshold for abnormality
        """
        self.volatility_window = volatility_window
        self.min_observations = min_observations
        self.abnormality_threshold = abnormality_threshold
        
        # History by event type and RV ticker
        self.move_history: dict = {}
    
    def add_event(
        self,
        event_type: EventType,
        rv_ticker: str,
        move: float,
    ):
        """Record a historical move."""
        key = (event_type, rv_ticker)
        if key not in self.move_history:
            self.move_history[key] = []
        self.move_history[key].append(move)
    
    def get_history(
        self,
        event_type: EventType,
        rv_ticker: str,
    ) -> np.ndarray:
        """Get historical moves for an event/RV combo."""
        key = (event_type, rv_ticker)
        return np.array(self.move_history.get(key, []))
    
    def analyze_move(
        self,
        rv_pre: RVObject,
        rv_post: RVObject,
        event: MacroEvent,
    ) -> EventMoveResult:
        """
        Analyze an event move with historical context.
        
        Args:
            rv_pre: RV object before event
            rv_post: RV object after event
            event: The macro event
        
        Returns:
            EventMoveResult with z-score computed from history
        """
        # Compute basic move
        result = compute_event_move(rv_pre, rv_post, event)
        result.abnormality_threshold = self.abnormality_threshold
        
        # Get historical moves
        history = self.get_history(event.event_type, result.rv_ticker)
        
        # Compute z-score if enough history
        if len(history) >= self.min_observations:
            result = compute_zscore(result, history, self.min_observations)
        
        # Add this move to history
        self.add_event(event.event_type, result.rv_ticker, result.delta)
        
        return result
    
    def analyze_curve_event(
        self,
        curve_pre: SOFRCurve,
        curve_post: SOFRCurve,
        event: MacroEvent,
        analyze_spreads: bool = True,
        analyze_flies: bool = True,
    ) -> List[EventMoveResult]:
        """
        Analyze all RV objects for a curve event.
        
        Args:
            curve_pre: Curve before event
            curve_post: Curve after event
            event: The macro event
            analyze_spreads: Whether to analyze calendar spreads
            analyze_flies: Whether to analyze butterflies
        
        Returns:
            List of EventMoveResult for all analyzed objects
        """
        results = []
        
        if analyze_spreads:
            for i in range(len(curve_pre) - 1):
                spread_pre = calendar_spread(curve_pre, i)
                spread_post = calendar_spread(curve_post, i)
                result = self.analyze_move(spread_pre, spread_post, event)
                results.append(result)
        
        if analyze_flies:
            for i in range(1, len(curve_pre) - 1):
                fly_pre = butterfly(curve_pre, i)
                fly_post = butterfly(curve_post, i)
                result = self.analyze_move(fly_pre, fly_post, event)
                results.append(result)
        
        return results
    
    def get_abnormal_moves(
        self,
        results: List[EventMoveResult],
    ) -> List[EventMoveResult]:
        """Filter to only abnormal moves."""
        return [r for r in results if r.is_abnormal]
    
    def summary_statistics(self) -> pd.DataFrame:
        """Get summary statistics for all tracked event/RV combinations."""
        data = []
        for (event_type, rv_ticker), moves in self.move_history.items():
            moves_arr = np.array(moves)
            data.append({
                "event_type": event_type.value,
                "rv_ticker": rv_ticker,
                "count": len(moves),
                "mean_bps": np.mean(moves_arr) * 100,
                "std_bps": np.std(moves_arr, ddof=1) * 100 if len(moves) > 1 else np.nan,
                "min_bps": np.min(moves_arr) * 100,
                "max_bps": np.max(moves_arr) * 100,
            })
        return pd.DataFrame(data)
