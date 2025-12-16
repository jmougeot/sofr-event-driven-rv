"""
Visualization utilities for SOFR RV analysis.

Provides plotting functions for:
- Curve visualization
- Event move distributions
- Reversal analysis
- Backtest performance
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from src.sofr_rv.models import SOFRCurve, MacroEvent
from src.sofr_rv.event_analysis import EventMoveResult
from src.sofr_rv.reversal import ReversalResult, ReversalRegressionResult
from src.sofr_rv.backtest import BacktestResult


def setup_style():
    """Set up matplotlib style for consistent visualizations."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (12, 6)
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.labelsize'] = 10


def plot_curve(
    curve: SOFRCurve,
    ax: Optional[plt.Axes] = None,
    title: str = "SOFR Curve",
    show_prices: bool = False,
) -> plt.Axes:
    """
    Plot a SOFR futures curve.
    
    Args:
        curve: SOFRCurve to plot
        ax: Matplotlib axes (creates new if None)
        title: Plot title
        show_prices: If True, show prices; if False, show implied rates
    
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    
    x = range(len(curve))
    y = curve.prices if show_prices else curve.implied_rates
    
    ax.plot(x, y, 'o-', linewidth=2, markersize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(curve.tickers, rotation=45, ha='right')
    
    ylabel = "Price" if show_prices else "Implied Rate (%)"
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Contract")
    ax.set_title(title)
    
    return ax


def plot_curve_comparison(
    curve_pre: SOFRCurve,
    curve_post: SOFRCurve,
    title: str = "Curve Pre vs Post Event",
    figsize: Tuple[int, int] = (14, 5),
) -> plt.Figure:
    """
    Compare two curves (pre and post event).
    
    Args:
        curve_pre: Curve before event
        curve_post: Curve after event
        title: Plot title
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Left: both curves
    x = range(len(curve_pre))
    axes[0].plot(x, curve_pre.implied_rates, 'o-', label='Pre', linewidth=2, markersize=6)
    axes[0].plot(x, curve_post.implied_rates, 's-', label='Post', linewidth=2, markersize=6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(curve_pre.tickers, rotation=45, ha='right')
    axes[0].set_ylabel("Implied Rate (%)")
    axes[0].set_xlabel("Contract")
    axes[0].set_title("Implied Rates")
    axes[0].legend()
    
    # Right: changes
    changes = (curve_post.implied_rates - curve_pre.implied_rates) * 100  # in bps
    colors = ['green' if c > 0 else 'red' for c in changes]
    axes[1].bar(x, changes, color=colors, alpha=0.7)
    axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(curve_pre.tickers, rotation=45, ha='right')
    axes[1].set_ylabel("Change (bps)")
    axes[1].set_xlabel("Contract")
    axes[1].set_title("Rate Changes")
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig


def plot_zscore_distribution(
    zscores: np.ndarray,
    title: str = "Z-Score Distribution",
    ax: Optional[plt.Axes] = None,
    threshold: float = 2.0,
) -> plt.Axes:
    """
    Plot distribution of z-scores with threshold lines.
    
    Args:
        zscores: Array of z-scores
        title: Plot title
        ax: Matplotlib axes
        threshold: Threshold for abnormality
    
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Histogram with KDE
    sns.histplot(zscores, kde=True, ax=ax, color='steelblue', alpha=0.6)
    
    # Threshold lines
    ax.axvline(x=threshold, color='red', linestyle='--', linewidth=2, label=f'+{threshold}σ')
    ax.axvline(x=-threshold, color='red', linestyle='--', linewidth=2, label=f'-{threshold}σ')
    
    # Statistics
    mean_z = np.mean(zscores)
    std_z = np.std(zscores)
    pct_abnormal = np.mean(np.abs(zscores) >= threshold) * 100
    
    stats_text = f'Mean: {mean_z:.2f}\nStd: {std_z:.2f}\n|z|≥{threshold}: {pct_abnormal:.1f}%'
    ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.set_xlabel("Z-Score")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend()
    
    return ax


def plot_reversal_by_zscore(
    zscores: np.ndarray,
    reversals: np.ndarray,
    horizon: int,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Plot reversal vs z-score to visualize overreaction pattern.
    
    Args:
        zscores: Array of absolute z-scores
        reversals: Array of reversals (positive = reversal)
        horizon: Horizon in days
        title: Plot title
        ax: Matplotlib axes
    
    Returns:
        Matplotlib axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Scatter with regression line
    ax.scatter(zscores, reversals * 100, alpha=0.5, s=50)
    
    # Regression line
    if len(zscores) >= 5:
        z = np.polyfit(zscores, reversals * 100, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(zscores), max(zscores), 100)
        ax.plot(x_line, p(x_line), 'r-', linewidth=2, label=f'Slope: {z[0]:.2f}')
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel("|Z-Score|")
    ax.set_ylabel("Reversal (bps)")
    
    if title is None:
        title = f"Reversal vs Abnormality (h={horizon}d)"
    ax.set_title(title)
    ax.legend()
    
    return ax


def plot_backtest_pnl(
    result: BacktestResult,
    title: str = "Cumulative P&L",
    figsize: Tuple[int, int] = (14, 6),
) -> plt.Figure:
    """
    Plot cumulative P&L from backtest.
    
    Args:
        result: BacktestResult
        title: Plot title
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    if not result.trades:
        return fig
    
    df = result.to_dataframe()
    df = df.sort_values('event_date')
    
    # Left: Cumulative P&L
    cumsum = df['pnl_bps'].cumsum()
    axes[0].plot(range(len(cumsum)), cumsum, linewidth=2)
    axes[0].fill_between(range(len(cumsum)), 0, cumsum, alpha=0.3)
    axes[0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[0].set_xlabel("Trade Number")
    axes[0].set_ylabel("Cumulative P&L (bps)")
    axes[0].set_title("Cumulative P&L")
    
    # Right: P&L distribution
    colors = ['green' if x > 0 else 'red' for x in df['pnl_bps']]
    axes[1].hist(df['pnl_bps'], bins=20, color='steelblue', alpha=0.7, edgecolor='white')
    axes[1].axvline(x=0, color='black', linestyle='-', linewidth=1)
    axes[1].axvline(x=df['pnl_bps'].mean(), color='red', linestyle='--', 
                    linewidth=2, label=f"Mean: {df['pnl_bps'].mean():.2f}")
    axes[1].set_xlabel("P&L (bps)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("P&L Distribution")
    axes[1].legend()
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig


def plot_backtest_by_event(
    result: BacktestResult,
    title: str = "Performance by Event Type",
) -> plt.Figure:
    """
    Plot backtest results broken down by event type.
    
    Args:
        result: BacktestResult
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    if not result.by_event_type:
        return fig
    
    event_types = list(result.by_event_type.keys())
    
    # Number of trades
    n_trades = [result.by_event_type[e]['n_trades'] for e in event_types]
    axes[0].bar(event_types, n_trades, color='steelblue', alpha=0.7)
    axes[0].set_ylabel("Number of Trades")
    axes[0].set_title("Trades by Event Type")
    
    # Win rate
    win_rates = [result.by_event_type[e]['win_rate'] * 100 for e in event_types]
    colors = ['green' if w > 50 else 'red' for w in win_rates]
    axes[1].bar(event_types, win_rates, color=colors, alpha=0.7)
    axes[1].axhline(y=50, color='black', linestyle='--', linewidth=1)
    axes[1].set_ylabel("Win Rate (%)")
    axes[1].set_title("Win Rate by Event Type")
    
    # Total P&L
    pnls = [result.by_event_type[e]['total_pnl_bps'] for e in event_types]
    colors = ['green' if p > 0 else 'red' for p in pnls]
    axes[2].bar(event_types, pnls, color=colors, alpha=0.7)
    axes[2].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[2].set_ylabel("Total P&L (bps)")
    axes[2].set_title("P&L by Event Type")
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig


def plot_reversal_heatmap(
    bin_stats: pd.DataFrame,
    metric: str = "mean_reversal_bps",
    title: str = "Reversal by |z| Bin",
) -> plt.Figure:
    """
    Plot heatmap of reversal statistics by bins.
    
    Args:
        bin_stats: DataFrame from ReversalAnalyzer.compute_bin_statistics
        metric: Column to plot
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if bin_stats.empty:
        return fig
    
    # Create pivot for heatmap if we have 2D bins
    if 'eps_bin' in bin_stats.columns:
        pivot = bin_stats.pivot(index='z_bin', columns='eps_bin', values=metric)
        sns.heatmap(pivot, annot=True, fmt='.1f', cmap='RdYlGn', center=0, ax=ax)
    else:
        # Simple bar chart for 1D bins
        ax.bar(bin_stats['z_bin'], bin_stats[metric], color='steelblue', alpha=0.7)
        ax.set_xticklabels(bin_stats['z_bin'], rotation=45, ha='right')
    
    ax.set_title(title)
    
    plt.tight_layout()
    return fig


def create_event_report(
    event: MacroEvent,
    event_moves: List[EventMoveResult],
    reversals: Dict[str, Dict[int, ReversalResult]],
    figsize: Tuple[int, int] = (16, 12),
) -> plt.Figure:
    """
    Create a comprehensive report for a single event.
    
    Args:
        event: The macro event
        event_moves: List of EventMoveResult
        reversals: Dict mapping rv_ticker -> horizon -> ReversalResult
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    fig = plt.figure(figsize=figsize)
    
    # Layout: 2x3 grid
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # 1. Pre vs Post curves
    if event.has_curve_data():
        ax1 = fig.add_subplot(gs[0, 0])
        x = range(len(event.curve_pre))
        ax1.plot(x, event.curve_pre.implied_rates, 'o-', label='Pre', markersize=4)
        ax1.plot(x, event.curve_post.implied_rates, 's-', label='Post', markersize=4)
        ax1.set_title("Curve Pre/Post")
        ax1.legend(fontsize=8)
        ax1.set_ylabel("Rate (%)")
    
    # 2. Event moves (bps)
    ax2 = fig.add_subplot(gs[0, 1])
    tickers = [m.rv_ticker for m in event_moves]
    moves = [m.delta_bps for m in event_moves]
    colors = ['green' if m > 0 else 'red' for m in moves]
    ax2.barh(range(len(tickers)), moves, color=colors, alpha=0.7)
    ax2.set_yticks(range(len(tickers)))
    ax2.set_yticklabels(tickers, fontsize=8)
    ax2.axvline(x=0, color='black', linewidth=0.5)
    ax2.set_xlabel("Move (bps)")
    ax2.set_title("Event Moves")
    
    # 3. Z-scores
    ax3 = fig.add_subplot(gs[0, 2])
    zscores = [m.zscore if m.zscore else 0 for m in event_moves]
    colors = ['red' if abs(z) >= 2 else 'orange' if abs(z) >= 1.5 else 'green' for z in zscores]
    ax3.barh(range(len(tickers)), zscores, color=colors, alpha=0.7)
    ax3.axvline(x=2, color='red', linestyle='--', linewidth=1)
    ax3.axvline(x=-2, color='red', linestyle='--', linewidth=1)
    ax3.set_yticks(range(len(tickers)))
    ax3.set_yticklabels(tickers, fontsize=8)
    ax3.set_xlabel("Z-Score")
    ax3.set_title("Abnormality")
    
    # 4-6. Reversal by horizon (if available)
    if reversals:
        horizons = [1, 2, 5]
        for idx, h in enumerate(horizons):
            ax = fig.add_subplot(gs[1, idx])
            
            rev_data = []
            for ticker in tickers[:10]:  # Limit for readability
                if ticker in reversals and h in reversals[ticker]:
                    rev_data.append(reversals[ticker][h].reversal_bps)
                else:
                    rev_data.append(0)
            
            if rev_data:
                colors = ['green' if r > 0 else 'red' for r in rev_data]
                ax.barh(range(len(rev_data)), rev_data, color=colors, alpha=0.7)
                ax.axvline(x=0, color='black', linewidth=0.5)
            
            ax.set_xlabel(f"Reversal (bps)")
            ax.set_title(f"h={h}d Reversal")
    
    fig.suptitle(
        f"{event.event_type.value} - {event.event_date.strftime('%Y-%m-%d')}", 
        fontsize=14, fontweight='bold'
    )
    
    return fig
