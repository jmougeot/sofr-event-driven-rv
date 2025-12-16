"""
Tests for SOFR RV Framework.
"""

import pytest
import numpy as np
from datetime import datetime

from src.sofr_rv.models import SOFRContract, SOFRCurve, MacroEvent, EventType
from src.sofr_rv.rv_objects import (
    calendar_spread,
    butterfly,
    all_calendar_spreads,
    all_butterflies,
)
from src.sofr_rv.event_analysis import (
    compute_event_move,
    compute_zscore,
    EventAnalyzer,
)
from src.sofr_rv.curve_factors import (
    compute_level,
    compute_slope,
    compute_curvature,
    compute_curve_factors,
)
from src.sofr_rv.reversal import compute_reversal
from src.sofr_rv.signals import (
    SignalConfig,
    generate_signal,
    SignalDirection,
)
from src.sofr_rv.utils import generate_synthetic_curve, generate_synthetic_event


class TestModels:
    """Tests for data models."""
    
    def test_sofr_contract_implied_rate(self):
        """Test implied rate calculation."""
        contract = SOFRContract(
            ticker="SFRZ24",
            expiry=datetime(2024, 12, 18),
            price=95.50,
            timestamp=datetime.now(),
        )
        
        assert contract.implied_rate == pytest.approx(4.50)
        assert contract.implied_rate_bps == pytest.approx(450.0)
    
    def test_sofr_curve_creation(self):
        """Test curve creation and ordering."""
        contracts = [
            SOFRContract("SFRH25", datetime(2025, 3, 19), 95.00, datetime.now()),
            SOFRContract("SFRZ24", datetime(2024, 12, 18), 95.50, datetime.now()),
            SOFRContract("SFRM25", datetime(2025, 6, 18), 94.50, datetime.now()),
        ]
        
        curve = SOFRCurve(contracts=contracts, timestamp=datetime.now())
        
        # Should be sorted by expiry
        assert len(curve) == 3
        assert curve[0].ticker == "SFRZ24"
        assert curve[1].ticker == "SFRH25"
        assert curve[2].ticker == "SFRM25"
    
    def test_macro_event_surprise(self):
        """Test economic surprise calculation."""
        event = MacroEvent(
            event_type=EventType.NFP,
            event_date=datetime(2024, 12, 6),
            actual=200.0,
            expected=180.0,
        )
        
        assert event.surprise == pytest.approx(20.0)
        assert event.surprise_pct == pytest.approx(11.11, rel=0.01)


class TestRVObjects:
    """Tests for RV object calculations."""
    
    @pytest.fixture
    def sample_curve(self):
        """Create a sample curve for testing."""
        return generate_synthetic_curve(
            base_rate=4.5,
            slope=-0.03,
            curvature=0.0,
            noise_std=0.0,
            n_contracts=5,
        )
    
    def test_calendar_spread(self, sample_curve):
        """Test calendar spread calculation."""
        spread = calendar_spread(sample_curve, 0)
        
        assert spread.front_ticker == sample_curve[0].ticker
        assert spread.back_ticker == sample_curve[1].ticker
        # With negative slope, spread should be negative
        assert spread.spread < 0
    
    def test_butterfly(self, sample_curve):
        """Test butterfly calculation."""
        fly = butterfly(sample_curve, 2)
        
        assert fly.wing1_ticker == sample_curve[1].ticker
        assert fly.body_ticker == sample_curve[2].ticker
        assert fly.wing2_ticker == sample_curve[3].ticker
    
    def test_all_spreads_count(self, sample_curve):
        """Test that correct number of spreads are generated."""
        spreads = all_calendar_spreads(sample_curve)
        assert len(spreads) == len(sample_curve) - 1
    
    def test_all_butterflies_count(self, sample_curve):
        """Test that correct number of butterflies are generated."""
        flies = all_butterflies(sample_curve)
        assert len(flies) == len(sample_curve) - 2


class TestEventAnalysis:
    """Tests for event analysis."""
    
    def test_zscore_computation(self):
        """Test z-score calculation."""
        from src.sofr_rv.event_analysis import EventMoveResult
        
        event = MacroEvent(
            event_type=EventType.NFP,
            event_date=datetime(2024, 12, 6),
        )
        
        move = EventMoveResult(
            event=event,
            rv_ticker="TEST",
            value_pre=0.0,
            value_post=0.1,
            delta=0.1,
            delta_bps=10.0,
        )
        
        # Historical moves with std of ~0.05
        historical = np.array([0.05, -0.04, 0.03, -0.06, 0.04, 
                               -0.03, 0.05, -0.05, 0.04, -0.04,
                               0.05, -0.03])
        
        result = compute_zscore(move, historical)
        
        assert result.zscore is not None
        assert abs(result.zscore) > 1.5  # 0.1 is about 2 std from mean
    
    def test_event_analyzer(self):
        """Test event analyzer with history."""
        analyzer = EventAnalyzer(abnormality_threshold=2.0)
        
        # Add some history
        for _ in range(20):
            analyzer.add_event(EventType.NFP, "TEST", np.random.normal(0, 0.02))
        
        history = analyzer.get_history(EventType.NFP, "TEST")
        assert len(history) == 20


class TestCurveFactors:
    """Tests for curve factor calculations."""
    
    def test_level_computation(self):
        """Test level factor."""
        rates = np.array([4.5, 4.4, 4.3, 4.2, 4.1])
        level = compute_level(rates)
        assert level == pytest.approx(4.3)
    
    def test_slope_computation(self):
        """Test slope factor."""
        rates = np.array([4.5, 4.4, 4.3, 4.2, 4.1])
        slope = compute_slope(rates)
        assert slope == pytest.approx(-0.4)  # 4.1 - 4.5
    
    def test_curvature_computation(self):
        """Test curvature factor."""
        # Linear curve should have zero curvature
        rates = np.array([4.5, 4.4, 4.3, 4.2, 4.1])
        curv = compute_curvature(rates)
        assert curv == pytest.approx(0.0)
        
        # Convex curve should have positive curvature
        rates_convex = np.array([4.5, 4.35, 4.3, 4.35, 4.5])
        curv_convex = compute_curvature(rates_convex)
        assert curv_convex < 0  # Body is lower than average of wings


class TestReversal:
    """Tests for reversal analysis."""
    
    def test_reversal_positive(self):
        """Test positive reversal (market reverses)."""
        # Initial up move, then market comes back down
        result = compute_reversal(
            initial_move=0.1,  # Up 10bp
            post_value=4.6,
            horizon_value=4.55,  # Came down
            rv_ticker="TEST",
            horizon_days=1,
        )
        
        assert result.is_reversal
        assert result.reversal > 0
        assert result.reversal_pct == pytest.approx(50.0)
    
    def test_reversal_negative(self):
        """Test negative reversal (continuation)."""
        # Initial up move, market continues up
        result = compute_reversal(
            initial_move=0.1,
            post_value=4.6,
            horizon_value=4.65,  # Continued up
            rv_ticker="TEST",
            horizon_days=1,
        )
        
        assert not result.is_reversal
        assert result.reversal < 0


class TestSignals:
    """Tests for signal generation."""
    
    def test_signal_generation_abnormal(self):
        """Test signal generation for abnormal move."""
        from src.sofr_rv.event_analysis import EventMoveResult
        
        event = MacroEvent(
            event_type=EventType.NFP,
            event_date=datetime(2024, 12, 6),
        )
        
        # Create abnormal move (z > 2)
        move = EventMoveResult(
            event=event,
            rv_ticker="TEST",
            value_pre=0.0,
            value_post=0.1,
            delta=0.1,
            delta_bps=10.0,
            sigma=0.03,
            zscore=3.0,
            is_abnormal=True,
        )
        
        config = SignalConfig(z_threshold=2.0, require_both=False)
        signal = generate_signal(move, None, event, config)
        
        assert signal.is_valid
        assert signal.direction == SignalDirection.SHORT  # Mean reversion
    
    def test_signal_generation_normal(self):
        """Test no signal for normal move."""
        from src.sofr_rv.event_analysis import EventMoveResult
        
        event = MacroEvent(
            event_type=EventType.NFP,
            event_date=datetime(2024, 12, 6),
        )
        
        # Normal move (z < 2)
        move = EventMoveResult(
            event=event,
            rv_ticker="TEST",
            value_pre=0.0,
            value_post=0.02,
            delta=0.02,
            delta_bps=2.0,
            sigma=0.03,
            zscore=0.67,
            is_abnormal=False,
        )
        
        config = SignalConfig(z_threshold=2.0, require_both=True)
        signal = generate_signal(move, None, event, config)
        
        assert not signal.is_valid
        assert signal.direction == SignalDirection.FLAT


class TestUtils:
    """Tests for utility functions."""
    
    def test_synthetic_curve_generation(self):
        """Test synthetic curve generation."""
        curve = generate_synthetic_curve(
            base_rate=4.5,
            n_contracts=8,
            noise_std=0.0,
        )
        
        assert len(curve) == 8
        assert curve[0].implied_rate == pytest.approx(4.5, abs=0.1)
    
    def test_synthetic_event_generation(self):
        """Test synthetic event generation."""
        curve = generate_synthetic_curve(base_rate=4.5, n_contracts=8)
        
        event = generate_synthetic_event(
            event_type=EventType.CPI,
            event_date=datetime(2024, 12, 11),
            curve_pre=curve,
            shock_magnitude=0.1,
        )
        
        assert event.has_curve_data()
        assert event.event_type == EventType.CPI
        assert len(event.curve_post) == len(event.curve_pre)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
