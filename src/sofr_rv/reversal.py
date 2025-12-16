"""
Reversal Analysis Module.

Implements the overreaction test via post-event reversal:
- Reversal metric: Rev(h) = -sign(ΔX) · (X_{t+h} - X_post)
- Conditional reversal regression
- Statistical tests for mean reversion
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from src.sofr_rv.models import MacroEvent, EventType
from src.sofr_rv.event_analysis import EventMoveResult
from src.sofr_rv.curve_factors import FactorRegressionResult


@dataclass
class ReversalResult:
    """
    Result of reversal analysis at a specific horizon.
    
    Rev(h) = -sign(ΔX) · (X_{t+h} - X_post)
    
    Positive reversal = market moved back against initial reaction
    Negative reversal = continuation of initial move
    
    Attributes:
        rv_ticker: RV object identifier
        horizon_days: Horizon in trading days
        initial_move: The event move ΔX
        post_value: Value immediately after event
        horizon_value: Value at horizon
        raw_change: X_{t+h} - X_post
        reversal: The signed reversal metric
        reversal_pct: Reversal as percentage of initial move
        is_reversal: Whether market reversed (reversal > 0)
    """
    rv_ticker: str
    horizon_days: int
    initial_move: float
    post_value: float
    horizon_value: float
    raw_change: float
    reversal: float
    reversal_pct: Optional[float]
    is_reversal: bool
    
    @property
    def reversal_bps(self) -> float:
        """Reversal in basis points."""
        return self.reversal * 100
    
    @property
    def raw_change_bps(self) -> float:
        """Raw change in basis points."""
        return self.raw_change * 100
    
    def __repr__(self) -> str:
        dir_str = "REV" if self.is_reversal else "CONT"
        pct_str = f", {self.reversal_pct:.1f}%" if self.reversal_pct else ""
        return f"Reversal({self.rv_ticker}, h={self.horizon_days}: {dir_str}{pct_str})"


def compute_reversal(
    initial_move: float,
    post_value: float,
    horizon_value: float,
    rv_ticker: str,
    horizon_days: int,
) -> ReversalResult:
    """
    Compute the reversal metric for a single horizon.
    
    Rev(h) = -sign(ΔX) · (X_{t+h} - X_post)
    
    Args:
        initial_move: The event move ΔX
        post_value: RV value immediately after event
        horizon_value: RV value at horizon h
        rv_ticker: Identifier for the RV object
        horizon_days: Horizon in trading days
    
    Returns:
        ReversalResult
    """
    raw_change = horizon_value - post_value
    
    if abs(initial_move) < 1e-10:
        # No meaningful initial move
        reversal = 0.0
        reversal_pct = None
    else:
        sign_move = np.sign(initial_move)
        reversal = -sign_move * raw_change
        reversal_pct = (reversal / abs(initial_move)) * 100
    
    is_reversal = reversal > 0
    
    return ReversalResult(
        rv_ticker=rv_ticker,
        horizon_days=horizon_days,
        initial_move=initial_move,
        post_value=post_value,
        horizon_value=horizon_value,
        raw_change=raw_change,
        reversal=reversal,
        reversal_pct=reversal_pct,
        is_reversal=is_reversal,
    )


def compute_multi_horizon_reversal(
    initial_move: float,
    post_value: float,
    horizon_values: Dict[int, float],
    rv_ticker: str,
) -> Dict[int, ReversalResult]:
    """
    Compute reversal at multiple horizons.
    
    Args:
        initial_move: The event move ΔX
        post_value: RV value immediately after event
        horizon_values: Dict mapping horizon_days -> value at horizon
        rv_ticker: Identifier for the RV object
    
    Returns:
        Dict mapping horizon_days -> ReversalResult
    """
    results = {}
    for horizon, value in horizon_values.items():
        results[horizon] = compute_reversal(
            initial_move=initial_move,
            post_value=post_value,
            horizon_value=value,
            rv_ticker=rv_ticker,
            horizon_days=horizon,
        )
    return results


@dataclass
class ReversalRegressionResult:
    """
    Result of conditional reversal regression.
    
    Rev(h) = γ₀ + γ₁|z| + γ₂|ε| + u
    
    Evidence for overreaction:
    - γ₁ > 0: larger abnormal moves reverse more
    - γ₂ > 0: larger dislocations reverse more
    
    Attributes:
        horizon_days: The horizon analyzed
        gamma_0: Intercept (unconditional reversal)
        gamma_1: Coefficient on |z| (abnormality)
        gamma_2: Coefficient on |ε| (dislocation)
        gamma_1_pvalue: P-value for γ₁
        gamma_2_pvalue: P-value for γ₂
        r_squared: R² of the regression
        n_observations: Number of events in sample
        mean_reversal: Unconditional mean reversal
        hit_rate: Fraction of events with positive reversal
    """
    horizon_days: int
    gamma_0: float
    gamma_1: float
    gamma_2: float
    gamma_1_pvalue: float
    gamma_2_pvalue: float
    gamma_1_tstat: float
    gamma_2_tstat: float
    r_squared: float
    n_observations: int
    mean_reversal: float
    hit_rate: float
    
    @property
    def gamma_1_significant(self) -> bool:
        """Is γ₁ significantly positive?"""
        return self.gamma_1 > 0 and self.gamma_1_pvalue < 0.05
    
    @property
    def gamma_2_significant(self) -> bool:
        """Is γ₂ significantly positive?"""
        return self.gamma_2 > 0 and self.gamma_2_pvalue < 0.05
    
    @property
    def overreaction_evidence(self) -> str:
        """Summarize evidence for overreaction."""
        if self.gamma_1_significant and self.gamma_2_significant:
            return "STRONG"
        elif self.gamma_1_significant or self.gamma_2_significant:
            return "MODERATE"
        elif self.gamma_1 > 0 or self.gamma_2 > 0:
            return "WEAK"
        else:
            return "NONE"
    
    def __repr__(self) -> str:
        return (
            f"ReversalReg(h={self.horizon_days}, γ₁={self.gamma_1:.3f}*, "
            f"γ₂={self.gamma_2:.3f}, evidence={self.overreaction_evidence})"
        )


def reversal_regression(
    reversals: np.ndarray,
    abs_zscores: np.ndarray,
    abs_residuals: np.ndarray,
    horizon_days: int,
) -> ReversalRegressionResult:
    """
    Run conditional reversal regression.
    
    Rev(h) = γ₀ + γ₁|z| + γ₂|ε| + u
    
    Args:
        reversals: Array of reversal values
        abs_zscores: Array of |z| values
        abs_residuals: Array of |ε| values
        horizon_days: The horizon being analyzed
    
    Returns:
        ReversalRegressionResult
    """
    n = len(reversals)
    
    if n < 10:
        raise ValueError(f"Need at least 10 observations, got {n}")
    
    # Build regression
    X = np.column_stack([abs_zscores, abs_residuals])
    X = sm.add_constant(X)
    
    model = sm.OLS(reversals, X)
    results = model.fit()
    
    # Extract results
    gamma_0 = results.params[0]
    gamma_1 = results.params[1]
    gamma_2 = results.params[2]
    
    gamma_1_tstat = results.tvalues[1]
    gamma_2_tstat = results.tvalues[2]
    gamma_1_pvalue = results.pvalues[1]
    gamma_2_pvalue = results.pvalues[2]
    
    mean_reversal = np.mean(reversals)
    hit_rate = np.mean(reversals > 0)
    
    return ReversalRegressionResult(
        horizon_days=horizon_days,
        gamma_0=gamma_0,
        gamma_1=gamma_1,
        gamma_2=gamma_2,
        gamma_1_pvalue=gamma_1_pvalue,
        gamma_2_pvalue=gamma_2_pvalue,
        gamma_1_tstat=gamma_1_tstat,
        gamma_2_tstat=gamma_2_tstat,
        r_squared=results.rsquared,
        n_observations=n,
        mean_reversal=mean_reversal,
        hit_rate=hit_rate,
    )


class ReversalAnalyzer:
    """
    Comprehensive reversal analyzer for event-driven studies.
    
    Maintains history of events and computes reversal statistics
    across multiple horizons and conditioning variables.
    """
    
    def __init__(self, horizons: List[int] = [1, 2, 5]):
        """
        Initialize ReversalAnalyzer.
        
        Args:
            horizons: List of horizons to analyze (in trading days)
        """
        self.horizons = horizons
        
        # Store by RV ticker
        self.events: Dict[str, List[dict]] = {}
    
    def add_event(
        self,
        rv_ticker: str,
        event_move: EventMoveResult,
        factor_result: Optional[FactorRegressionResult],
        horizon_values: Dict[int, float],
    ):
        """
        Add an event observation with reversal data.
        
        Args:
            rv_ticker: RV object identifier
            event_move: EventMoveResult from initial analysis
            factor_result: FactorRegressionResult (optional)
            horizon_values: Dict mapping horizon -> value at horizon
        """
        if rv_ticker not in self.events:
            self.events[rv_ticker] = []
        
        # Compute reversals
        reversals = compute_multi_horizon_reversal(
            initial_move=event_move.delta,
            post_value=event_move.value_post,
            horizon_values=horizon_values,
            rv_ticker=rv_ticker,
        )
        
        self.events[rv_ticker].append({
            "event_move": event_move,
            "factor_result": factor_result,
            "reversals": reversals,
            "zscore": event_move.zscore,
            "residual": factor_result.residual if factor_result else None,
        })
    
    def get_reversal_data(
        self,
        rv_ticker: str,
        horizon: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get arrays for reversal regression.
        
        Args:
            rv_ticker: RV object identifier
            horizon: Horizon in trading days
        
        Returns:
            Tuple of (reversals, abs_zscores, abs_residuals)
        """
        if rv_ticker not in self.events:
            return np.array([]), np.array([]), np.array([])
        
        reversals = []
        zscores = []
        residuals = []
        
        for e in self.events[rv_ticker]:
            if e["zscore"] is None or e["residual"] is None:
                continue
            if horizon not in e["reversals"]:
                continue
            
            rev_result = e["reversals"][horizon]
            reversals.append(rev_result.reversal)
            zscores.append(abs(e["zscore"]))
            residuals.append(abs(e["residual"]))
        
        return np.array(reversals), np.array(zscores), np.array(residuals)
    
    def run_regression(
        self,
        rv_ticker: str,
        horizon: int,
    ) -> Optional[ReversalRegressionResult]:
        """
        Run reversal regression for a specific RV/horizon.
        
        Args:
            rv_ticker: RV object identifier
            horizon: Horizon in trading days
        
        Returns:
            ReversalRegressionResult or None if insufficient data
        """
        reversals, zscores, residuals = self.get_reversal_data(rv_ticker, horizon)
        
        if len(reversals) < 10:
            return None
        
        return reversal_regression(reversals, zscores, residuals, horizon)
    
    def run_all_regressions(
        self,
        rv_ticker: str,
    ) -> Dict[int, Optional[ReversalRegressionResult]]:
        """
        Run reversal regression for all horizons.
        
        Args:
            rv_ticker: RV object identifier
        
        Returns:
            Dict mapping horizon -> ReversalRegressionResult
        """
        results = {}
        for h in self.horizons:
            results[h] = self.run_regression(rv_ticker, h)
        return results
    
    def compute_bin_statistics(
        self,
        rv_ticker: str,
        horizon: int,
        z_bins: List[float] = [0, 1, 2, 3, np.inf],
        eps_bins: List[float] = [0, 0.5, 1, 1.5, np.inf],
    ) -> pd.DataFrame:
        """
        Compute reversal statistics by bins of |z| and |ε|.
        
        Args:
            rv_ticker: RV object identifier
            horizon: Horizon in trading days
            z_bins: Bin edges for |z|
            eps_bins: Bin edges for |ε|
        
        Returns:
            DataFrame with binned statistics
        """
        reversals, zscores, residuals = self.get_reversal_data(rv_ticker, horizon)
        
        if len(reversals) < 5:
            return pd.DataFrame()
        
        # Create bins
        z_labels = [f"|z|∈[{z_bins[i]:.1f},{z_bins[i+1]:.1f})" 
                   for i in range(len(z_bins)-1)]
        eps_labels = [f"|ε|∈[{eps_bins[i]:.2f},{eps_bins[i+1]:.2f})" 
                     for i in range(len(eps_bins)-1)]
        
        z_binned = pd.cut(zscores, bins=z_bins, labels=z_labels)
        
        results = []
        for z_bin in z_labels:
            mask = z_binned == z_bin
            if mask.sum() < 2:
                continue
            
            bin_reversals = reversals[mask]
            results.append({
                "z_bin": z_bin,
                "n": len(bin_reversals),
                "mean_reversal_bps": np.mean(bin_reversals) * 100,
                "hit_rate": np.mean(bin_reversals > 0),
                "std_bps": np.std(bin_reversals, ddof=1) * 100,
            })
        
        return pd.DataFrame(results)
    
    def summary(self, rv_ticker: str) -> pd.DataFrame:
        """
        Get summary statistics for all horizons.
        
        Args:
            rv_ticker: RV object identifier
        
        Returns:
            DataFrame with summary by horizon
        """
        data = []
        for h in self.horizons:
            reversals, zscores, residuals = self.get_reversal_data(rv_ticker, h)
            
            if len(reversals) < 2:
                continue
            
            reg_result = self.run_regression(rv_ticker, h)
            
            data.append({
                "horizon": h,
                "n_events": len(reversals),
                "mean_reversal_bps": np.mean(reversals) * 100,
                "hit_rate": np.mean(reversals > 0),
                "gamma_1": reg_result.gamma_1 if reg_result else np.nan,
                "gamma_2": reg_result.gamma_2 if reg_result else np.nan,
                "evidence": reg_result.overreaction_evidence if reg_result else "N/A",
            })
        
        return pd.DataFrame(data)


def compute_cumulative_reversal(
    initial_move: float,
    post_value: float,
    value_series: pd.Series,
    rv_ticker: str,
) -> pd.DataFrame:
    """
    Compute cumulative reversal path over time.
    
    Args:
        initial_move: The event move ΔX
        post_value: Value immediately after event
        value_series: Time series of values (index = days after event)
        rv_ticker: RV object identifier
    
    Returns:
        DataFrame with reversal metrics over time
    """
    if abs(initial_move) < 1e-10:
        return pd.DataFrame()
    
    sign_move = np.sign(initial_move)
    
    results = []
    for days, value in value_series.items():
        raw_change = value - post_value
        reversal = -sign_move * raw_change
        reversal_pct = (reversal / abs(initial_move)) * 100
        
        results.append({
            "days": days,
            "value": value,
            "raw_change_bps": raw_change * 100,
            "reversal_bps": reversal * 100,
            "reversal_pct": reversal_pct,
            "is_reversal": reversal > 0,
        })
    
    df = pd.DataFrame(results)
    df["rv_ticker"] = rv_ticker
    return df
