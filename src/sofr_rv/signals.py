"""
Trading Signals Module.

Implements the trading rule prototype:
- Signal generation based on abnormality and dislocation thresholds
- Position sizing with volatility targeting
- Exit rules (time stop, profit target)
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.sofr_rv.models import MacroEvent, Position
from src.sofr_rv.event_analysis import EventMoveResult
from src.sofr_rv.curve_factors import FactorRegressionResult


class SignalDirection(Enum):
    """Trading signal direction."""
    LONG = 1
    SHORT = -1
    FLAT = 0


class ExitReason(Enum):
    """Reason for position exit."""
    TIME_STOP = "time_stop"
    PROFIT_TARGET = "profit_target"
    STOP_LOSS = "stop_loss"
    MANUAL = "manual"


@dataclass
class OverreactionSignal:
    """
    Trading signal for overreaction strategy.
    
    Entry conditions:
    - |z| > z_threshold (abnormal move)
    - |ε| > eps_threshold (local dislocation)
    
    Trade direction = mean reversion on X:
    - pos = -sign(ΔX)
    
    Attributes:
        rv_ticker: RV object identifier
        event: The macro event
        event_move: EventMoveResult
        factor_result: FactorRegressionResult
        direction: Trade direction (+1 long, -1 short)
        signal_strength: Combined signal strength
        z_score: Abnormality z-score
        residual_z: Dislocation z-score
        recommended_size: Suggested position size
        entry_level: Entry price/level
        timestamp: Signal generation time
    """
    rv_ticker: str
    event: MacroEvent
    event_move: EventMoveResult
    factor_result: Optional[FactorRegressionResult]
    direction: SignalDirection
    signal_strength: float
    z_score: float
    residual_z: Optional[float]
    recommended_size: float
    entry_level: float
    timestamp: datetime
    
    @property
    def is_valid(self) -> bool:
        """Check if signal is valid (non-flat direction)."""
        return self.direction != SignalDirection.FLAT
    
    def __repr__(self) -> str:
        dir_str = "LONG" if self.direction == SignalDirection.LONG else "SHORT"
        return (
            f"Signal({self.rv_ticker}: {dir_str}, "
            f"z={self.z_score:.2f}, strength={self.signal_strength:.2f})"
        )


@dataclass
class SignalConfig:
    """
    Configuration for signal generation.
    
    Attributes:
        z_threshold: Minimum |z| for abnormality
        eps_threshold: Minimum |ε| for dislocation (percentile or absolute)
        eps_is_percentile: Whether eps_threshold is percentile
        require_both: Require both z and eps thresholds
        vol_target: Target volatility for position sizing
        max_position: Maximum position size
        profit_target_pct: Profit target as % of initial move reversal
        time_stop_days: Time stop in trading days
        stop_loss_mult: Stop loss as multiple of entry sigma
    """
    z_threshold: float = 2.0
    eps_threshold: float = 0.8  # 80th percentile or 0.8 in absolute terms
    eps_is_percentile: bool = True
    require_both: bool = True
    vol_target: float = 0.001  # 10 bps annualized
    max_position: float = 10.0
    profit_target_pct: float = 30.0  # 30% reversal
    time_stop_days: int = 5
    stop_loss_mult: float = 2.0


def generate_signal(
    event_move: EventMoveResult,
    factor_result: Optional[FactorRegressionResult],
    event: MacroEvent,
    config: SignalConfig,
    historical_residuals: Optional[np.ndarray] = None,
) -> OverreactionSignal:
    """
    Generate trading signal from event analysis.
    
    Entry conditions:
    - |z| > z_threshold (abnormal move)
    - |ε| > eps_threshold (local dislocation)
    
    Direction = -sign(ΔX) (mean reversion)
    
    Args:
        event_move: EventMoveResult from event analysis
        factor_result: FactorRegressionResult (optional)
        event: The macro event
        config: SignalConfig with thresholds
        historical_residuals: Historical residuals for percentile calculation
    
    Returns:
        OverreactionSignal
    """
    z_score = event_move.zscore if event_move.zscore is not None else 0.0
    residual_z = factor_result.residual_zscore if factor_result else None
    
    # Check z threshold
    z_pass = abs(z_score) >= config.z_threshold
    
    # Check epsilon threshold
    eps_pass = False
    if factor_result is not None:
        if config.eps_is_percentile and historical_residuals is not None:
            # Use percentile threshold
            if len(historical_residuals) >= 10:
                threshold_val = np.percentile(
                    np.abs(historical_residuals), 
                    config.eps_threshold * 100
                )
                eps_pass = abs(factor_result.residual) >= threshold_val
        else:
            # Use absolute threshold
            eps_pass = (
                residual_z is not None and 
                abs(residual_z) >= config.eps_threshold
            )
    
    # Determine if we have a signal
    if config.require_both:
        has_signal = z_pass and eps_pass
    else:
        has_signal = z_pass or eps_pass
    
    # Compute direction and strength
    if has_signal:
        # Mean reversion: trade opposite to initial move
        if event_move.delta > 0:
            direction = SignalDirection.SHORT
        else:
            direction = SignalDirection.LONG
        
        # Signal strength = combination of |z| and |ε_z|
        z_component = abs(z_score) / config.z_threshold
        eps_component = abs(residual_z) if residual_z else 1.0
        signal_strength = (z_component + eps_component) / 2
    else:
        direction = SignalDirection.FLAT
        signal_strength = 0.0
    
    # Compute recommended size
    recommended_size = compute_position_size(
        sigma=event_move.sigma if event_move.sigma else 0.01,
        vol_target=config.vol_target,
        max_position=config.max_position,
    )
    
    return OverreactionSignal(
        rv_ticker=event_move.rv_ticker,
        event=event,
        event_move=event_move,
        factor_result=factor_result,
        direction=direction,
        signal_strength=signal_strength,
        z_score=z_score,
        residual_z=residual_z,
        recommended_size=recommended_size,
        entry_level=event_move.value_post,
        timestamp=event.event_date,
    )


def compute_position_size(
    sigma: float,
    vol_target: float,
    max_position: float,
    min_position: float = 0.1,
) -> float:
    """
    Compute position size using volatility targeting.
    
    w = clip(k / σ, -w_max, w_max)
    
    Args:
        sigma: Conditional volatility of the RV object
        vol_target: Target volatility (k in the formula)
        max_position: Maximum position size
        min_position: Minimum position size
    
    Returns:
        Position size
    """
    if sigma < 1e-10:
        return min_position
    
    raw_size = vol_target / sigma
    return np.clip(raw_size, min_position, max_position)


def generate_signals(
    event_moves: List[EventMoveResult],
    factor_results: List[Optional[FactorRegressionResult]],
    event: MacroEvent,
    config: SignalConfig,
    historical_residuals_map: Optional[Dict[str, np.ndarray]] = None,
) -> List[OverreactionSignal]:
    """
    Generate signals for multiple RV objects.
    
    Args:
        event_moves: List of EventMoveResult
        factor_results: List of FactorRegressionResult (same order)
        event: The macro event
        config: SignalConfig
        historical_residuals_map: Dict mapping rv_ticker -> historical residuals
    
    Returns:
        List of OverreactionSignal (only valid signals)
    """
    signals = []
    
    for move, factor in zip(event_moves, factor_results):
        hist_resid = None
        if historical_residuals_map and move.rv_ticker in historical_residuals_map:
            hist_resid = historical_residuals_map[move.rv_ticker]
        
        signal = generate_signal(
            event_move=move,
            factor_result=factor,
            event=event,
            config=config,
            historical_residuals=hist_resid,
        )
        
        if signal.is_valid:
            signals.append(signal)
    
    return signals


def rank_signals(
    signals: List[OverreactionSignal],
    top_n: Optional[int] = None,
) -> List[OverreactionSignal]:
    """
    Rank signals by strength and return top N.
    
    Args:
        signals: List of signals
        top_n: Number of top signals to return (None = all)
    
    Returns:
        Sorted list of signals (strongest first)
    """
    sorted_signals = sorted(signals, key=lambda s: s.signal_strength, reverse=True)
    
    if top_n is not None:
        return sorted_signals[:top_n]
    return sorted_signals


@dataclass
class ExitRule:
    """
    Exit rule configuration.
    
    Attributes:
        time_stop_days: Exit after N days
        profit_target_pct: Exit if reversal reaches X%
        stop_loss_pct: Exit if loss reaches X% of initial move
        trailing_stop: Use trailing stop instead of fixed
    """
    time_stop_days: int = 5
    profit_target_pct: float = 30.0
    stop_loss_pct: float = 100.0  # Stop if move continues by same amount
    trailing_stop: bool = False


def check_exit(
    position: Position,
    current_value: float,
    days_held: int,
    initial_move: float,
    entry_value: float,
    rules: ExitRule,
) -> Tuple[bool, Optional[ExitReason]]:
    """
    Check if position should be exited.
    
    Args:
        position: Current position
        current_value: Current value of the RV object
        days_held: Number of days position has been held
        initial_move: The original event move ΔX
        entry_value: Value at entry (post-event)
        rules: ExitRule configuration
    
    Returns:
        Tuple of (should_exit, reason)
    """
    if abs(initial_move) < 1e-10:
        return True, ExitReason.MANUAL
    
    # Compute reversal progress
    change_since_entry = current_value - entry_value
    sign_move = np.sign(initial_move)
    reversal = -sign_move * change_since_entry
    reversal_pct = (reversal / abs(initial_move)) * 100
    
    # Check time stop
    if days_held >= rules.time_stop_days:
        return True, ExitReason.TIME_STOP
    
    # Check profit target
    if reversal_pct >= rules.profit_target_pct:
        return True, ExitReason.PROFIT_TARGET
    
    # Check stop loss (negative reversal = continuation)
    if reversal_pct <= -rules.stop_loss_pct:
        return True, ExitReason.STOP_LOSS
    
    return False, None


def create_position_from_signal(
    signal: OverreactionSignal,
    actual_size: Optional[float] = None,
) -> Position:
    """
    Create a Position from an OverreactionSignal.
    
    Args:
        signal: The trading signal
        actual_size: Override size (uses recommended if None)
    
    Returns:
        Position object
    """
    size = actual_size if actual_size is not None else signal.recommended_size
    
    return Position(
        ticker=signal.rv_ticker,
        direction=signal.direction.value,
        size=size,
        entry_price=signal.entry_level,
        entry_time=signal.timestamp,
    )


class SignalTracker:
    """
    Track signals and positions over time.
    """
    
    def __init__(self, config: SignalConfig):
        """
        Initialize SignalTracker.
        
        Args:
            config: Signal configuration
        """
        self.config = config
        self.signals: List[OverreactionSignal] = []
        self.positions: List[Position] = []
        self.closed_positions: List[Position] = []
    
    def add_signal(self, signal: OverreactionSignal):
        """Record a signal."""
        self.signals.append(signal)
    
    def open_position(self, signal: OverreactionSignal, size: Optional[float] = None):
        """Open a position from a signal."""
        position = create_position_from_signal(signal, size)
        self.positions.append(position)
        return position
    
    def close_position(
        self,
        position: Position,
        exit_price: float,
        exit_time: datetime,
    ):
        """Close a position."""
        position.exit_price = exit_price
        position.exit_time = exit_time
        
        if position in self.positions:
            self.positions.remove(position)
        self.closed_positions.append(position)
    
    def get_open_positions(self) -> List[Position]:
        """Get list of open positions."""
        return [p for p in self.positions if p.is_open]
    
    def get_pnl_summary(self) -> pd.DataFrame:
        """Get P&L summary for closed positions."""
        if not self.closed_positions:
            return pd.DataFrame()
        
        data = []
        for p in self.closed_positions:
            data.append({
                "ticker": p.ticker,
                "direction": "LONG" if p.direction > 0 else "SHORT",
                "size": p.size,
                "entry_price": p.entry_price,
                "exit_price": p.exit_price,
                "pnl": p.pnl,
                "entry_time": p.entry_time,
                "exit_time": p.exit_time,
            })
        
        return pd.DataFrame(data)
    
    def get_signal_summary(self) -> pd.DataFrame:
        """Get summary of all signals."""
        if not self.signals:
            return pd.DataFrame()
        
        data = []
        for s in self.signals:
            data.append({
                "ticker": s.rv_ticker,
                "direction": s.direction.name,
                "z_score": s.z_score,
                "residual_z": s.residual_z,
                "strength": s.signal_strength,
                "entry_level": s.entry_level,
                "timestamp": s.timestamp,
            })
        
        return pd.DataFrame(data)
