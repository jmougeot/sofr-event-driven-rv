"""
Utility functions and synthetic data generation.

Provides:
- Synthetic SOFR curve generation for testing
- Event data simulation
- Helper functions for data manipulation
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import random

import numpy as np
import pandas as pd

from src.sofr_rv.models import (
    SOFRContract,
    SOFRCurve,
    MacroEvent,
    EventType,
    EventWindow,
)


def generate_sofr_tickers(
    start_year: int = 2024,
    start_quarter: int = 1,
    n_contracts: int = 12,
) -> List[str]:
    """
    Generate SOFR futures ticker symbols.
    
    Format: SFRXNN where X is month code and NN is year
    Month codes: H (Mar), M (Jun), U (Sep), Z (Dec)
    
    Args:
        start_year: Starting year
        start_quarter: Starting quarter (1-4)
        n_contracts: Number of contracts to generate
    
    Returns:
        List of ticker strings
    """
    month_codes = {1: 'H', 2: 'M', 3: 'U', 4: 'Z'}
    
    tickers = []
    year = start_year
    quarter = start_quarter
    
    for _ in range(n_contracts):
        ticker = f"SFR{month_codes[quarter]}{year % 100:02d}"
        tickers.append(ticker)
        
        quarter += 1
        if quarter > 4:
            quarter = 1
            year += 1
    
    return tickers


def generate_synthetic_curve(
    base_rate: float = 4.5,
    slope: float = -0.05,
    curvature: float = 0.02,
    noise_std: float = 0.02,
    n_contracts: int = 12,
    timestamp: Optional[datetime] = None,
) -> SOFRCurve:
    """
    Generate a synthetic SOFR curve.
    
    Args:
        base_rate: Starting implied rate (%)
        slope: Rate change per contract (negative = inverted)
        curvature: Curvature factor
        noise_std: Standard deviation of random noise
        n_contracts: Number of contracts
        timestamp: Curve timestamp
    
    Returns:
        SOFRCurve object
    """
    if timestamp is None:
        timestamp = datetime.now()
    
    tickers = generate_sofr_tickers(n_contracts=n_contracts)
    
    contracts = []
    for i, ticker in enumerate(tickers):
        # Quadratic rate structure with noise
        x = i / (n_contracts - 1) if n_contracts > 1 else 0
        rate = base_rate + slope * i + curvature * (x - 0.5) ** 2 * 10
        rate += np.random.normal(0, noise_std)
        
        price = 100.0 - rate
        expiry = timestamp + timedelta(days=90 * (i + 1))
        
        contract = SOFRContract(
            ticker=ticker,
            expiry=expiry,
            price=price,
            timestamp=timestamp,
        )
        contracts.append(contract)
    
    return SOFRCurve(contracts=contracts, timestamp=timestamp)


def generate_event_shock(
    curve: SOFRCurve,
    shock_level: float = 0.1,  # Parallel shock in %
    shock_slope: float = 0.0,
    shock_curvature: float = 0.0,
    noise_std: float = 0.01,
) -> SOFRCurve:
    """
    Apply a shock to a curve to simulate an event move.
    
    Args:
        curve: Base curve
        shock_level: Parallel rate shock
        shock_slope: Additional slope shock
        shock_curvature: Additional curvature shock
        noise_std: Idiosyncratic noise per contract
    
    Returns:
        New SOFRCurve with shocked rates
    """
    n = len(curve)
    new_contracts = []
    
    for i, contract in enumerate(curve.contracts):
        # Compute shock
        x = i / (n - 1) if n > 1 else 0
        shock = (
            shock_level +
            shock_slope * (x - 0.5) +
            shock_curvature * ((x - 0.5) ** 2 - 0.25) +
            np.random.normal(0, noise_std)
        )
        
        new_rate = contract.implied_rate + shock
        new_price = 100.0 - new_rate
        
        new_contract = SOFRContract(
            ticker=contract.ticker,
            expiry=contract.expiry,
            price=new_price,
            timestamp=curve.timestamp,
            dv01=contract.dv01,
        )
        new_contracts.append(new_contract)
    
    return SOFRCurve(contracts=new_contracts, timestamp=curve.timestamp)


def generate_synthetic_event(
    event_type: EventType,
    event_date: datetime,
    curve_pre: SOFRCurve,
    shock_magnitude: float = 0.1,
    shock_is_abnormal: bool = False,
    abnormal_multiplier: float = 2.5,
) -> MacroEvent:
    """
    Generate a synthetic macro event with curve data.
    
    Args:
        event_type: Type of event
        event_date: Event date
        curve_pre: Pre-event curve
        shock_magnitude: Base shock magnitude
        shock_is_abnormal: Whether this is an abnormal event
        abnormal_multiplier: Multiplier for abnormal events
    
    Returns:
        MacroEvent with pre/post curves
    """
    # Apply abnormal multiplier if needed
    if shock_is_abnormal:
        shock_magnitude *= abnormal_multiplier
    
    # Random direction
    direction = np.random.choice([-1, 1])
    shock_level = direction * shock_magnitude
    
    # Random slope and curvature components
    shock_slope = np.random.normal(0, shock_magnitude * 0.3)
    shock_curvature = np.random.normal(0, shock_magnitude * 0.2)
    
    # Generate post-event curve
    curve_post = generate_event_shock(
        curve_pre,
        shock_level=shock_level,
        shock_slope=shock_slope,
        shock_curvature=shock_curvature,
    )
    curve_post = SOFRCurve(
        contracts=[
            SOFRContract(
                ticker=c.ticker,
                expiry=c.expiry,
                price=c.price,
                timestamp=event_date,
                dv01=c.dv01,
            )
            for c in curve_post.contracts
        ],
        timestamp=event_date,
    )
    
    # Generate economic data
    actual = np.random.uniform(150, 300) if event_type == EventType.NFP else np.random.uniform(2, 5)
    expected = actual + np.random.normal(0, actual * 0.1) * (-direction)
    
    return MacroEvent(
        event_type=event_type,
        event_date=event_date,
        release_time=event_date,
        actual=actual,
        expected=expected,
        curve_pre=curve_pre,
        curve_post=curve_post,
    )


def generate_horizon_curves(
    event: MacroEvent,
    horizons: List[int] = [1, 2, 5],
    reversal_tendency: float = 0.3,
    noise_std: float = 0.01,
) -> Dict[int, SOFRCurve]:
    """
    Generate curves at various horizons after an event.
    
    Includes mean-reversion tendency for overreaction simulation.
    
    Args:
        event: MacroEvent with post curve
        horizons: List of horizon days
        reversal_tendency: Fraction of move to revert (on average)
        noise_std: Additional noise
    
    Returns:
        Dict mapping horizon -> SOFRCurve
    """
    if not event.has_curve_data():
        return {}
    
    horizon_curves = {0: event.curve_post}
    
    pre_rates = event.curve_pre.implied_rates
    post_rates = event.curve_post.implied_rates
    initial_move = post_rates - pre_rates
    
    for h in horizons:
        # Compute reversal with some randomness
        reversal_fraction = reversal_tendency * (1 + np.random.uniform(-0.5, 0.5))
        reversal = -initial_move * reversal_fraction * (h / max(horizons))
        
        new_rates = post_rates + reversal + np.random.normal(0, noise_std, len(post_rates))
        
        new_contracts = []
        for i, contract in enumerate(event.curve_post.contracts):
            new_price = 100.0 - new_rates[i]
            new_timestamp = event.event_date + timedelta(days=h)
            
            new_contract = SOFRContract(
                ticker=contract.ticker,
                expiry=contract.expiry,
                price=new_price,
                timestamp=new_timestamp,
                dv01=contract.dv01,
            )
            new_contracts.append(new_contract)
        
        horizon_curves[h] = SOFRCurve(
            contracts=new_contracts,
            timestamp=event.event_date + timedelta(days=h),
        )
    
    return horizon_curves


def generate_synthetic_dataset(
    n_events: int = 50,
    start_date: datetime = datetime(2023, 1, 1),
    event_types: List[EventType] = [EventType.NFP, EventType.CPI, EventType.FOMC],
    abnormal_rate: float = 0.15,
    base_rate: float = 4.5,
    rate_trend: float = -0.01,  # Monthly trend
    horizons: List[int] = [1, 2, 5],
) -> Tuple[List[MacroEvent], Dict[datetime, Dict[int, SOFRCurve]]]:
    """
    Generate a complete synthetic dataset for backtesting.
    
    Args:
        n_events: Number of events to generate
        start_date: Starting date
        event_types: Types of events to include
        abnormal_rate: Fraction of events that are abnormal
        base_rate: Starting base rate
        rate_trend: Monthly rate trend
        horizons: Horizons for reversal analysis
    
    Returns:
        Tuple of (events, horizon_curves_map)
    """
    events = []
    horizon_curves_map = {}
    
    current_date = start_date
    current_rate = base_rate
    
    for i in range(n_events):
        # Pick event type
        event_type = random.choice(event_types)
        
        # Advance date (roughly 1-2 weeks between events)
        current_date += timedelta(days=random.randint(7, 14))
        current_rate += rate_trend * random.uniform(0.5, 1.5)
        
        # Generate base curve
        curve_pre = generate_synthetic_curve(
            base_rate=current_rate,
            slope=-0.03 + np.random.normal(0, 0.01),
            curvature=0.02 + np.random.normal(0, 0.005),
            noise_std=0.015,
            timestamp=current_date,
        )
        
        # Determine if abnormal
        is_abnormal = random.random() < abnormal_rate
        
        # Generate event
        event = generate_synthetic_event(
            event_type=event_type,
            event_date=current_date,
            curve_pre=curve_pre,
            shock_magnitude=0.05 + np.random.exponential(0.03),
            shock_is_abnormal=is_abnormal,
            abnormal_multiplier=2.0 + np.random.uniform(0, 1),
        )
        events.append(event)
        
        # Generate horizon curves (with higher reversal for abnormal events)
        reversal = 0.4 if is_abnormal else 0.2
        horizon_curves = generate_horizon_curves(
            event,
            horizons=horizons,
            reversal_tendency=reversal,
        )
        horizon_curves_map[current_date] = horizon_curves
    
    return events, horizon_curves_map


def resample_curve_to_daily(
    curves: Dict[datetime, SOFRCurve],
    start_date: datetime,
    end_date: datetime,
) -> pd.DataFrame:
    """
    Resample curve observations to daily frequency.
    
    Args:
        curves: Dict mapping dates to curves
        start_date: Start date
        end_date: End date
    
    Returns:
        DataFrame with daily observations
    """
    dates = pd.date_range(start_date, end_date, freq='D')
    
    # Get all tickers from first curve
    first_curve = next(iter(curves.values()))
    tickers = first_curve.tickers
    
    data = {ticker: [] for ticker in tickers}
    data['date'] = []
    
    last_curve = first_curve
    
    for date in dates:
        if date in curves:
            last_curve = curves[date]
        
        data['date'].append(date)
        for i, ticker in enumerate(tickers):
            if i < len(last_curve):
                data[ticker].append(last_curve[i].implied_rate)
            else:
                data[ticker].append(np.nan)
    
    return pd.DataFrame(data)


def compute_event_calendar(
    events: List[MacroEvent],
) -> pd.DataFrame:
    """
    Create an event calendar DataFrame.
    
    Args:
        events: List of MacroEvent objects
    
    Returns:
        DataFrame with event details
    """
    data = []
    for event in events:
        data.append({
            'date': event.event_date,
            'type': event.event_type.value,
            'actual': event.actual,
            'expected': event.expected,
            'surprise': event.surprise,
            'surprise_pct': event.surprise_pct,
            'has_curves': event.has_curve_data(),
        })
    
    return pd.DataFrame(data).sort_values('date')
