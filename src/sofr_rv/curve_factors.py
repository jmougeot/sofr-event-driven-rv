"""
Curve Factor Model.

Implements curve factors for explaining event moves:
- Level (L): Average rate across strip
- Slope (SL): Far rate - Near rate
- Curvature (C): Mid rate - (Near + Far)/2

And factor regression to decompose event moves into:
- Systematic component (explained by curve factors)
- Idiosyncratic residual (local dislocation)
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from src.sofr_rv.models import SOFRCurve


@dataclass
class CurveFactors:
    """
    Curve factors computed from a strip of SOFR contracts.
    
    Attributes:
        level: Average rate across the strip
        slope: Far rate - Near rate
        curvature: Mid rate - (Near + Far)/2
        near_idx: Index of near contract
        mid_idx: Index of mid contract
        far_idx: Index of far contract
        rates: Array of all rates used
    """
    level: float
    slope: float
    curvature: float
    near_idx: int
    mid_idx: int
    far_idx: int
    rates: np.ndarray
    
    @property
    def level_bps(self) -> float:
        """Level in basis points."""
        return self.level * 100
    
    @property
    def slope_bps(self) -> float:
        """Slope in basis points."""
        return self.slope * 100
    
    @property
    def curvature_bps(self) -> float:
        """Curvature in basis points."""
        return self.curvature * 100
    
    def as_array(self) -> np.ndarray:
        """Return factors as numpy array [L, SL, C]."""
        return np.array([self.level, self.slope, self.curvature])
    
    def __repr__(self) -> str:
        return (
            f"CurveFactors(L={self.level_bps:.2f}bp, "
            f"SL={self.slope_bps:.2f}bp, C={self.curvature_bps:.2f}bp)"
        )


def compute_level(rates: np.ndarray) -> float:
    """
    Compute the Level factor (average rate).
    
    L = (1/K) * Σ r_j
    
    Args:
        rates: Array of implied rates
    
    Returns:
        Level factor value
    """
    return np.mean(rates)


def compute_slope(
    rates: np.ndarray,
    near_idx: int = 0,
    far_idx: Optional[int] = None,
) -> float:
    """
    Compute the Slope factor.
    
    SL = r_far - r_near
    
    Args:
        rates: Array of implied rates
        near_idx: Index of near contract (default: 0)
        far_idx: Index of far contract (default: last)
    
    Returns:
        Slope factor value
    """
    if far_idx is None:
        far_idx = len(rates) - 1
    return rates[far_idx] - rates[near_idx]


def compute_curvature(
    rates: np.ndarray,
    near_idx: int = 0,
    mid_idx: Optional[int] = None,
    far_idx: Optional[int] = None,
) -> float:
    """
    Compute the Curvature factor.
    
    C = r_mid - (r_near + r_far)/2
    
    Args:
        rates: Array of implied rates
        near_idx: Index of near contract
        mid_idx: Index of mid contract (default: middle of array)
        far_idx: Index of far contract (default: last)
    
    Returns:
        Curvature factor value
    """
    if far_idx is None:
        far_idx = len(rates) - 1
    if mid_idx is None:
        mid_idx = len(rates) // 2
    
    return rates[mid_idx] - (rates[near_idx] + rates[far_idx]) / 2


def compute_curve_factors(
    curve: SOFRCurve,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    near_idx: Optional[int] = None,
    mid_idx: Optional[int] = None,
    far_idx: Optional[int] = None,
) -> CurveFactors:
    """
    Compute all curve factors from a SOFR curve.
    
    Args:
        curve: SOFRCurve object
        start_idx: Start index for the strip
        end_idx: End index for the strip (exclusive)
        near_idx: Override for near contract index
        mid_idx: Override for mid contract index
        far_idx: Override for far contract index
    
    Returns:
        CurveFactors object
    """
    if end_idx is None:
        end_idx = len(curve)
    
    rates = curve.implied_rates[start_idx:end_idx]
    n = len(rates)
    
    # Default indices relative to subset
    if near_idx is None:
        near_idx = 0
    if far_idx is None:
        far_idx = n - 1
    if mid_idx is None:
        mid_idx = n // 2
    
    level = compute_level(rates)
    slope = compute_slope(rates, near_idx, far_idx)
    curvature = compute_curvature(rates, near_idx, mid_idx, far_idx)
    
    return CurveFactors(
        level=level,
        slope=slope,
        curvature=curvature,
        near_idx=near_idx + start_idx,  # Absolute indices
        mid_idx=mid_idx + start_idx,
        far_idx=far_idx + start_idx,
        rates=rates,
    )


def compute_factor_changes(
    factors_pre: CurveFactors,
    factors_post: CurveFactors,
) -> np.ndarray:
    """
    Compute changes in curve factors around an event.
    
    ΔL, ΔSL, ΔC = post - pre
    
    Args:
        factors_pre: Factors before event
        factors_post: Factors after event
    
    Returns:
        Array of [ΔL, ΔSL, ΔC]
    """
    return factors_post.as_array() - factors_pre.as_array()


@dataclass
class FactorRegressionResult:
    """
    Result of factor regression for event move decomposition.
    
    ΔX = α + β_L·ΔL + β_SL·ΔSL + β_C·ΔC + ε
    
    Attributes:
        alpha: Intercept
        beta_level: Loading on level factor
        beta_slope: Loading on slope factor
        beta_curvature: Loading on curvature factor
        residual: Unexplained component (local dislocation)
        residual_zscore: Residual normalized by historical std
        fitted_move: Model-predicted move
        actual_move: Actual observed move
        r_squared: R² of the factor model
        factor_contributions: Dict with each factor's contribution
    """
    alpha: float
    beta_level: float
    beta_slope: float
    beta_curvature: float
    residual: float
    residual_zscore: Optional[float]
    fitted_move: float
    actual_move: float
    r_squared: float
    factor_contributions: dict
    
    @property
    def residual_bps(self) -> float:
        """Residual in basis points."""
        return self.residual * 100
    
    @property
    def is_dislocation(self) -> bool:
        """Check if residual indicates a local dislocation."""
        if self.residual_zscore is not None:
            return abs(self.residual_zscore) > 1.5
        return False
    
    def __repr__(self) -> str:
        z_str = f", εz={self.residual_zscore:.2f}" if self.residual_zscore else ""
        return (
            f"FactorRegResult(ε={self.residual_bps:.2f}bp{z_str}, "
            f"R²={self.r_squared:.3f})"
        )


def factor_regression(
    target_move: float,
    factor_changes: np.ndarray,
    historical_targets: Optional[np.ndarray] = None,
    historical_factors: Optional[np.ndarray] = None,
    historical_residuals: Optional[np.ndarray] = None,
) -> FactorRegressionResult:
    """
    Perform factor regression to decompose an event move.
    
    ΔX = α + β_L·ΔL + β_SL·ΔSL + β_C·ΔC + ε
    
    If historical data is provided, estimates betas from history.
    Otherwise, uses simplified decomposition.
    
    Args:
        target_move: The move to decompose (e.g., spread change)
        factor_changes: Array of [ΔL, ΔSL, ΔC]
        historical_targets: Historical target moves for regression
        historical_factors: Historical factor changes (N x 3 array)
        historical_residuals: Historical residuals for z-score
    
    Returns:
        FactorRegressionResult
    """
    delta_L, delta_SL, delta_C = factor_changes
    
    if historical_targets is not None and historical_factors is not None:
        # Full regression with historical data
        if len(historical_targets) < 10:
            # Not enough data for regression, use simplified approach
            return _simplified_factor_decomposition(
                target_move, factor_changes, historical_residuals
            )
        
        # Run OLS regression
        X = sm.add_constant(historical_factors)
        model = sm.OLS(historical_targets, X)
        results = model.fit()
        
        alpha = results.params[0]
        beta_L = results.params[1]
        beta_SL = results.params[2]
        beta_C = results.params[3]
        r_squared = results.rsquared
        
    else:
        # Simplified approach: assume equal sensitivity
        alpha = 0.0
        beta_L = 1.0
        beta_SL = 0.5
        beta_C = 0.5
        r_squared = np.nan
    
    # Compute fitted value and residual
    fitted_move = alpha + beta_L * delta_L + beta_SL * delta_SL + beta_C * delta_C
    residual = target_move - fitted_move
    
    # Compute factor contributions
    factor_contributions = {
        "level": beta_L * delta_L,
        "slope": beta_SL * delta_SL,
        "curvature": beta_C * delta_C,
        "alpha": alpha,
        "residual": residual,
    }
    
    # Compute residual z-score if historical residuals provided
    residual_zscore = None
    if historical_residuals is not None and len(historical_residuals) >= 10:
        sigma_resid = np.std(historical_residuals, ddof=1)
        if sigma_resid > 1e-10:
            residual_zscore = residual / sigma_resid
    
    return FactorRegressionResult(
        alpha=alpha,
        beta_level=beta_L,
        beta_slope=beta_SL,
        beta_curvature=beta_C,
        residual=residual,
        residual_zscore=residual_zscore,
        fitted_move=fitted_move,
        actual_move=target_move,
        r_squared=r_squared,
        factor_contributions=factor_contributions,
    )


def _simplified_factor_decomposition(
    target_move: float,
    factor_changes: np.ndarray,
    historical_residuals: Optional[np.ndarray] = None,
) -> FactorRegressionResult:
    """Simplified factor decomposition without historical regression."""
    delta_L, delta_SL, delta_C = factor_changes
    
    # Simple heuristic: level explains most, slope/curv secondary
    fitted_from_level = delta_L
    residual = target_move - fitted_from_level
    
    residual_zscore = None
    if historical_residuals is not None and len(historical_residuals) >= 5:
        sigma = np.std(historical_residuals, ddof=1)
        if sigma > 1e-10:
            residual_zscore = residual / sigma
    
    return FactorRegressionResult(
        alpha=0.0,
        beta_level=1.0,
        beta_slope=0.0,
        beta_curvature=0.0,
        residual=residual,
        residual_zscore=residual_zscore,
        fitted_move=fitted_from_level,
        actual_move=target_move,
        r_squared=np.nan,
        factor_contributions={
            "level": delta_L,
            "slope": 0.0,
            "curvature": 0.0,
            "alpha": 0.0,
            "residual": residual,
        },
    )


class CurveFactorModel:
    """
    Maintains curve factor model with historical calibration.
    
    Tracks historical factor changes and residuals for each
    RV object type, enabling proper z-score computation.
    """
    
    def __init__(self, min_observations: int = 10):
        """
        Initialize CurveFactorModel.
        
        Args:
            min_observations: Minimum observations for regression
        """
        self.min_observations = min_observations
        
        # History by RV ticker
        self.target_history: dict = {}  # ticker -> list of moves
        self.factor_history: dict = {}  # ticker -> list of [ΔL, ΔSL, ΔC]
        self.residual_history: dict = {}  # ticker -> list of residuals
    
    def add_observation(
        self,
        rv_ticker: str,
        target_move: float,
        factor_changes: np.ndarray,
        residual: float,
    ):
        """Record historical observation."""
        if rv_ticker not in self.target_history:
            self.target_history[rv_ticker] = []
            self.factor_history[rv_ticker] = []
            self.residual_history[rv_ticker] = []
        
        self.target_history[rv_ticker].append(target_move)
        self.factor_history[rv_ticker].append(factor_changes)
        self.residual_history[rv_ticker].append(residual)
    
    def analyze_move(
        self,
        rv_ticker: str,
        target_move: float,
        factor_changes: np.ndarray,
    ) -> FactorRegressionResult:
        """
        Analyze an event move using historical calibration.
        
        Args:
            rv_ticker: Identifier for the RV object
            target_move: The observed move
            factor_changes: Array of [ΔL, ΔSL, ΔC]
        
        Returns:
            FactorRegressionResult with properly calibrated residuals
        """
        hist_targets = None
        hist_factors = None
        hist_residuals = None
        
        if rv_ticker in self.target_history:
            n = len(self.target_history[rv_ticker])
            if n >= self.min_observations:
                hist_targets = np.array(self.target_history[rv_ticker])
                hist_factors = np.array(self.factor_history[rv_ticker])
            hist_residuals = np.array(self.residual_history[rv_ticker])
        
        result = factor_regression(
            target_move=target_move,
            factor_changes=factor_changes,
            historical_targets=hist_targets,
            historical_factors=hist_factors,
            historical_residuals=hist_residuals,
        )
        
        # Record this observation
        self.add_observation(rv_ticker, target_move, factor_changes, result.residual)
        
        return result
    
    def get_factor_attribution(self, rv_ticker: str) -> pd.DataFrame:
        """
        Get historical factor attribution summary.
        
        Returns DataFrame showing how much of historical variance
        was explained by each factor.
        """
        if rv_ticker not in self.target_history:
            return pd.DataFrame()
        
        targets = np.array(self.target_history[rv_ticker])
        factors = np.array(self.factor_history[rv_ticker])
        residuals = np.array(self.residual_history[rv_ticker])
        
        total_var = np.var(targets)
        resid_var = np.var(residuals)
        explained_var = total_var - resid_var if total_var > 0 else 0
        
        return pd.DataFrame({
            "metric": ["Total Var", "Explained Var", "Residual Var", "R²"],
            "value_bps²": [
                total_var * 10000,
                explained_var * 10000,
                resid_var * 10000,
                explained_var / total_var if total_var > 0 else np.nan,
            ],
        })
