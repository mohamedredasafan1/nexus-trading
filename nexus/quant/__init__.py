"""Quant research engine — spread math, cointegration, factors, backtest, optimization."""

from nexus.quant.spread_math import (
    compute_spread,
    compute_z_score,
    compute_half_life,
    compute_hurst_exponent,
    variance_ratio_test,
    bollinger_bands,
)
from nexus.quant.performance import (
    compute_sharpe,
    compute_sortino,
    compute_calmar,
    compute_omega,
    full_performance_report,
)
from nexus.quant.kalman_filter import KalmanHedgeRatio, MultiPairKalmanTracker
from nexus.quant.cointegration import analyze_pair, find_cointegrated_pairs
from nexus.quant.backtest_engine import run_spread_backtest
from nexus.quant.backtest_detailed import run_spread_backtest_detailed
from nexus.quant.factor_engine import FactorEngine
from nexus.quant.monte_carlo import full_stress_test
from nexus.quant.walk_forward import walk_forward_optimize
from nexus.quant.param_optimizer import optimize_parameters
from nexus.quant.pair_scanner import PairScanner, PairCandidate, CointegractionTester, PairQualityScorer
from nexus.quant.factor_models import FactorModel, PCAFactorExtractor, CrossSectionalFactors
