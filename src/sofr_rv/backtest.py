"""
Backtesting Engine.

Implements a simple backtesting framework for the overreaction strategy:
- Event-by-event simulation
- P&L calculation with DV01 normalization
- Performance metrics and reporting
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.sofr_rv.models import MacroEvent, SOFRCurve, Position, EventType
from src.sofr_rv.event_analysis import EventAnalyzer, EventMoveResult
from src.sofr_rv.curve_factors import CurveFactorModel, compute_curve_factors, compute_factor_changes
from src.sofr_rv.reversal import ReversalAnalyzer, compute_reversal
from src.sofr_rv.signals import (
    SignalConfig, 
    OverreactionSignal, 
    generate_signal,
    ExitRule,
    check_exit,
    create_position_from_signal,
)
from src.sofr_rv.rv_objects import calendar_spread, butterfly


@dataclass
class TradeRecord:
    """
    Record of a completed trade.
    
    Attributes:
        event: The triggering event
        rv_ticker: RV object traded
        direction: +1 long, -1 short
        entry_value: Entry level
        exit_value: Exit level
        entry_time: Entry timestamp
        exit_time: Exit timestamp
        pnl_bps: P&L in basis points
        pnl_dv01: P&L normalized by DV01
        holding_days: Number of days held
        exit_reason: Why the trade was closed
        signal_strength: Original signal strength
        z_score: Original z-score
        residual_z: Original residual z-score
    """
    event: MacroEvent
    rv_ticker: str
    direction: int
    entry_value: float
    exit_value: float
    entry_time: datetime
    exit_time: datetime
    pnl_bps: float
    pnl_dv01: float
    holding_days: int
    exit_reason: str
    signal_strength: float
    z_score: float
    residual_z: Optional[float]


@dataclass
class BacktestResult:
    """
    Results from a backtest run.
    
    Attributes:
        trades: List of all completed trades
        total_pnl_bps: Total P&L in basis points
        total_pnl_dv01: Total DV01-normalized P&L
        n_trades: Number of trades
        win_rate: Fraction of profitable trades
        avg_pnl_bps: Average P&L per trade
        sharpe_ratio: Sharpe ratio of returns
        max_drawdown: Maximum drawdown
        by_event_type: Stats broken down by event type
        by_rv_type: Stats broken down by RV type
    """
    trades: List[TradeRecord]
    total_pnl_bps: float
    total_pnl_dv01: float
    n_trades: int
    win_rate: float
    avg_pnl_bps: float
    sharpe_ratio: float
    max_drawdown: float
    by_event_type: Dict[str, dict]
    by_rv_type: Dict[str, dict]
    config: SignalConfig
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert trades to DataFrame."""
        if not self.trades:
            return pd.DataFrame()
        
        data = []
        for t in self.trades:
            data.append({
                "event_type": t.event.event_type.value,
                "event_date": t.event.event_date,
                "rv_ticker": t.rv_ticker,
                "direction": "LONG" if t.direction > 0 else "SHORT",
                "entry_value": t.entry_value,
                "exit_value": t.exit_value,
                "pnl_bps": t.pnl_bps,
                "pnl_dv01": t.pnl_dv01,
                "holding_days": t.holding_days,
                "exit_reason": t.exit_reason,
                "signal_strength": t.signal_strength,
                "z_score": t.z_score,
                "residual_z": t.residual_z,
            })
        
        return pd.DataFrame(data)
    
    def summary(self) -> pd.DataFrame:
        """Get summary statistics."""
        return pd.DataFrame([{
            "n_trades": self.n_trades,
            "win_rate": f"{self.win_rate:.1%}",
            "total_pnl_bps": f"{self.total_pnl_bps:.2f}",
            "avg_pnl_bps": f"{self.avg_pnl_bps:.2f}",
            "sharpe_ratio": f"{self.sharpe_ratio:.2f}",
            "max_drawdown_bps": f"{self.max_drawdown:.2f}",
        }])
    
    def __repr__(self) -> str:
        return (
            f"BacktestResult(n={self.n_trades}, win_rate={self.win_rate:.1%}, "
            f"pnl={self.total_pnl_bps:.2f}bp, sharpe={self.sharpe_ratio:.2f})"
        )


class BacktestEngine:
    """
    Backtesting engine for the SOFR overreaction strategy.
    
    Simulates trading on historical events and computes performance metrics.
    """
    
    def __init__(
        self,
        signal_config: SignalConfig,
        exit_rules: ExitRule,
        dv01_per_contract: float = 25.0,
    ):
        """
        Initialize BacktestEngine.
        
        Args:
            signal_config: Configuration for signal generation
            exit_rules: Rules for position exits
            dv01_per_contract: DV01 per contract for normalization
        """
        self.signal_config = signal_config
        self.exit_rules = exit_rules
        self.dv01_per_contract = dv01_per_contract
        
        # Analysis components
        self.event_analyzer = EventAnalyzer(
            abnormality_threshold=signal_config.z_threshold
        )
        self.factor_model = CurveFactorModel()
        self.reversal_analyzer = ReversalAnalyzer()
        
        # Trade tracking
        self.trades: List[TradeRecord] = []
    
    def run_single_event(
        self,
        event: MacroEvent,
        horizon_curves: Dict[int, SOFRCurve],
        target_indices: Optional[List[int]] = None,
        trade_spreads: bool = True,
        trade_flies: bool = True,
    ) -> List[TradeRecord]:
        """
        Process a single event and generate trades.
        
        Args:
            event: MacroEvent with pre/post curves
            horizon_curves: Dict mapping horizon_days -> curve at horizon
            target_indices: Specific contract indices to trade (None = all)
            trade_spreads: Whether to trade calendar spreads
            trade_flies: Whether to trade butterflies
        
        Returns:
            List of TradeRecord for trades generated
        """
        if not event.has_curve_data():
            return []
        
        curve_pre = event.curve_pre
        curve_post = event.curve_post
        
        trades = []
        
        # Compute curve factors
        factors_pre = compute_curve_factors(curve_pre)
        factors_post = compute_curve_factors(curve_post)
        factor_changes = compute_factor_changes(factors_pre, factors_post)
        
        # Analyze calendar spreads
        if trade_spreads:
            n_spreads = len(curve_pre) - 1
            indices = target_indices if target_indices else range(n_spreads)
            
            for i in indices:
                if i >= n_spreads:
                    continue
                    
                spread_pre = calendar_spread(curve_pre, i)
                spread_post = calendar_spread(curve_post, i)
                
                # Event move analysis
                event_move = self.event_analyzer.analyze_move(
                    spread_pre, spread_post, event
                )
                
                # Factor regression
                factor_result = self.factor_model.analyze_move(
                    spread_pre.ticker,
                    event_move.delta,
                    factor_changes,
                )
                
                # Generate signal
                hist_resid = np.array(
                    self.factor_model.residual_history.get(spread_pre.ticker, [])
                )
                
                signal = generate_signal(
                    event_move=event_move,
                    factor_result=factor_result,
                    event=event,
                    config=self.signal_config,
                    historical_residuals=hist_resid[:-1] if len(hist_resid) > 1 else None,
                )
                
                # Execute trade if signal is valid
                if signal.is_valid:
                    trade = self._execute_trade(
                        signal=signal,
                        event=event,
                        horizon_curves=horizon_curves,
                        rv_getter=lambda c: calendar_spread(c, i).spread,
                    )
                    if trade:
                        trades.append(trade)
        
        # Analyze butterflies
        if trade_flies:
            n_flies = len(curve_pre) - 2
            indices = target_indices if target_indices else range(1, n_flies + 1)
            
            for i in indices:
                if i < 1 or i > n_flies:
                    continue
                
                fly_pre = butterfly(curve_pre, i)
                fly_post = butterfly(curve_post, i)
                
                # Event move analysis
                event_move = self.event_analyzer.analyze_move(
                    fly_pre, fly_post, event
                )
                
                # Factor regression
                factor_result = self.factor_model.analyze_move(
                    fly_pre.ticker,
                    event_move.delta,
                    factor_changes,
                )
                
                # Generate signal
                hist_resid = np.array(
                    self.factor_model.residual_history.get(fly_pre.ticker, [])
                )
                
                signal = generate_signal(
                    event_move=event_move,
                    factor_result=factor_result,
                    event=event,
                    config=self.signal_config,
                    historical_residuals=hist_resid[:-1] if len(hist_resid) > 1 else None,
                )
                
                # Execute trade if signal is valid
                if signal.is_valid:
                    trade = self._execute_trade(
                        signal=signal,
                        event=event,
                        horizon_curves=horizon_curves,
                        rv_getter=lambda c, idx=i: butterfly(c, idx).butterfly,
                    )
                    if trade:
                        trades.append(trade)
        
        self.trades.extend(trades)
        return trades
    
    def _execute_trade(
        self,
        signal: OverreactionSignal,
        event: MacroEvent,
        horizon_curves: Dict[int, SOFRCurve],
        rv_getter,
    ) -> Optional[TradeRecord]:
        """
        Execute a trade and determine exit.
        
        Args:
            signal: The trading signal
            event: The macro event
            horizon_curves: Curves at various horizons
            rv_getter: Function to extract RV value from curve
        
        Returns:
            TradeRecord or None
        """
        entry_value = signal.entry_level
        entry_time = event.event_date
        
        # Find exit point
        exit_value = None
        exit_time = None
        exit_reason = None
        
        for days in sorted(horizon_curves.keys()):
            if days == 0:
                continue
            
            curve = horizon_curves[days]
            try:
                current_value = rv_getter(curve)
            except (IndexError, KeyError):
                continue
            
            should_exit, reason = check_exit(
                position=None,  # Not using full position object here
                current_value=current_value,
                days_held=days,
                initial_move=signal.event_move.delta,
                entry_value=entry_value,
                rules=self.exit_rules,
            )
            
            if should_exit:
                exit_value = current_value
                exit_time = entry_time + timedelta(days=days)
                exit_reason = reason.value if reason else "unknown"
                break
        
        if exit_value is None:
            # Use last available horizon
            max_horizon = max(horizon_curves.keys())
            try:
                exit_value = rv_getter(horizon_curves[max_horizon])
                exit_time = entry_time + timedelta(days=max_horizon)
                exit_reason = "time_stop"
            except (IndexError, KeyError):
                return None
        
        # Compute P&L
        direction = signal.direction.value
        change = exit_value - entry_value
        pnl_bps = direction * change * 100  # Convert to bps
        pnl_dv01 = pnl_bps * self.dv01_per_contract / 100  # Normalize
        
        holding_days = (exit_time - entry_time).days if exit_time else 0
        
        return TradeRecord(
            event=event,
            rv_ticker=signal.rv_ticker,
            direction=direction,
            entry_value=entry_value,
            exit_value=exit_value,
            entry_time=entry_time,
            exit_time=exit_time,
            pnl_bps=pnl_bps,
            pnl_dv01=pnl_dv01,
            holding_days=holding_days,
            exit_reason=exit_reason,
            signal_strength=signal.signal_strength,
            z_score=signal.z_score,
            residual_z=signal.residual_z,
        )
    
    def run_backtest(
        self,
        events: List[MacroEvent],
        horizon_curves_map: Dict[datetime, Dict[int, SOFRCurve]],
        trade_spreads: bool = True,
        trade_flies: bool = True,
    ) -> BacktestResult:
        """
        Run full backtest over multiple events.
        
        Args:
            events: List of MacroEvent objects
            horizon_curves_map: Dict mapping event_date -> horizon_curves
            trade_spreads: Whether to trade calendar spreads
            trade_flies: Whether to trade butterflies
        
        Returns:
            BacktestResult with full performance analysis
        """
        self.trades = []  # Reset
        
        for event in events:
            if event.event_date in horizon_curves_map:
                horizon_curves = horizon_curves_map[event.event_date]
                self.run_single_event(
                    event=event,
                    horizon_curves=horizon_curves,
                    trade_spreads=trade_spreads,
                    trade_flies=trade_flies,
                )
        
        return self._compute_results()
    
    def _compute_results(self) -> BacktestResult:
        """Compute backtest results from trades."""
        if not self.trades:
            return BacktestResult(
                trades=[],
                total_pnl_bps=0.0,
                total_pnl_dv01=0.0,
                n_trades=0,
                win_rate=0.0,
                avg_pnl_bps=0.0,
                sharpe_ratio=0.0,
                max_drawdown=0.0,
                by_event_type={},
                by_rv_type={},
                config=self.signal_config,
            )
        
        pnls = np.array([t.pnl_bps for t in self.trades])
        
        total_pnl_bps = np.sum(pnls)
        total_pnl_dv01 = sum(t.pnl_dv01 for t in self.trades)
        n_trades = len(self.trades)
        win_rate = np.mean(pnls > 0)
        avg_pnl_bps = np.mean(pnls)
        
        # Sharpe ratio (assuming daily returns)
        if len(pnls) > 1 and np.std(pnls) > 0:
            sharpe_ratio = np.mean(pnls) / np.std(pnls) * np.sqrt(252 / 5)  # Annualized
        else:
            sharpe_ratio = 0.0
        
        # Maximum drawdown
        cumsum = np.cumsum(pnls)
        running_max = np.maximum.accumulate(cumsum)
        drawdown = running_max - cumsum
        max_drawdown = np.max(drawdown) if len(drawdown) > 0 else 0.0
        
        # By event type
        by_event_type = {}
        for event_type in EventType:
            type_trades = [t for t in self.trades if t.event.event_type == event_type]
            if type_trades:
                type_pnls = [t.pnl_bps for t in type_trades]
                by_event_type[event_type.value] = {
                    "n_trades": len(type_trades),
                    "total_pnl_bps": sum(type_pnls),
                    "win_rate": np.mean(np.array(type_pnls) > 0),
                    "avg_pnl_bps": np.mean(type_pnls),
                }
        
        # By RV type (spread vs fly)
        by_rv_type = {}
        spread_trades = [t for t in self.trades if "/" in t.rv_ticker and t.rv_ticker.count("/") == 1]
        fly_trades = [t for t in self.trades if t.rv_ticker.count("/") == 2]
        
        if spread_trades:
            spread_pnls = [t.pnl_bps for t in spread_trades]
            by_rv_type["spreads"] = {
                "n_trades": len(spread_trades),
                "total_pnl_bps": sum(spread_pnls),
                "win_rate": np.mean(np.array(spread_pnls) > 0),
                "avg_pnl_bps": np.mean(spread_pnls),
            }
        
        if fly_trades:
            fly_pnls = [t.pnl_bps for t in fly_trades]
            by_rv_type["butterflies"] = {
                "n_trades": len(fly_trades),
                "total_pnl_bps": sum(fly_pnls),
                "win_rate": np.mean(np.array(fly_pnls) > 0),
                "avg_pnl_bps": np.mean(fly_pnls),
            }
        
        return BacktestResult(
            trades=self.trades,
            total_pnl_bps=total_pnl_bps,
            total_pnl_dv01=total_pnl_dv01,
            n_trades=n_trades,
            win_rate=win_rate,
            avg_pnl_bps=avg_pnl_bps,
            sharpe_ratio=sharpe_ratio,
            max_drawdown=max_drawdown,
            by_event_type=by_event_type,
            by_rv_type=by_rv_type,
            config=self.signal_config,
        )
    
    def get_event_summary(self) -> pd.DataFrame:
        """Get summary of event analysis."""
        return self.event_analyzer.summary_statistics()
    
    def get_reversal_summary(self, rv_ticker: str) -> pd.DataFrame:
        """Get reversal analysis summary."""
        return self.reversal_analyzer.summary(rv_ticker)


def run_parameter_sweep(
    events: List[MacroEvent],
    horizon_curves_map: Dict[datetime, Dict[int, SOFRCurve]],
    z_thresholds: List[float] = [1.5, 2.0, 2.5],
    eps_thresholds: List[float] = [0.7, 0.8, 0.9],
    profit_targets: List[float] = [20, 30, 50],
) -> pd.DataFrame:
    """
    Run parameter sweep to find optimal configuration.
    
    Args:
        events: List of events
        horizon_curves_map: Curve data
        z_thresholds: Z-score thresholds to test
        eps_thresholds: Epsilon thresholds to test
        profit_targets: Profit targets to test
    
    Returns:
        DataFrame with results for each parameter combination
    """
    results = []
    
    for z_thresh in z_thresholds:
        for eps_thresh in eps_thresholds:
            for profit_target in profit_targets:
                config = SignalConfig(
                    z_threshold=z_thresh,
                    eps_threshold=eps_thresh,
                    profit_target_pct=profit_target,
                )
                
                exit_rules = ExitRule(
                    profit_target_pct=profit_target,
                )
                
                engine = BacktestEngine(config, exit_rules)
                result = engine.run_backtest(events, horizon_curves_map)
                
                results.append({
                    "z_threshold": z_thresh,
                    "eps_threshold": eps_thresh,
                    "profit_target": profit_target,
                    "n_trades": result.n_trades,
                    "total_pnl_bps": result.total_pnl_bps,
                    "win_rate": result.win_rate,
                    "sharpe_ratio": result.sharpe_ratio,
                    "avg_pnl_bps": result.avg_pnl_bps,
                })
    
    return pd.DataFrame(results)
