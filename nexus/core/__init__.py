"""Core execution engine — order management, position tracking, risk control."""

from nexus.core.engine import ExecutionEngine
from nexus.core.order_manager import OrderManager
from nexus.core.position_manager import PositionManager
from nexus.core.risk_engine import RiskEngine
from nexus.core.backtester import EventDrivenBacktester, BacktestReport
from nexus.core.signal_combiner import SignalCombiner, CompositeSignal
from nexus.core.system_orchestrator import SystemOrchestrator
from nexus.core.portfolio_optimizer import PortfolioOptimizer, MeanVarianceOptimizer, RiskParityOptimizer
