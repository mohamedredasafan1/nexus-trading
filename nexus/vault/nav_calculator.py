"""NAV calculator and fee distribution for Hyperliquid Vault.

Computes Net Asset Value (NAV) per share, tracks deposits/withdrawals,
calculates management and performance fees with high-water mark,
and distributes returns to depositors.

Features:
- NAV per share calculation with mark-to-market
- High-water mark performance fees
- Management fee accrual
- Deposit/withdrawal processing with NAV-based pricing
- Depositor ledger with individual PnL tracking
- Fee distribution and withdrawal queue management
"""

from __future__ import annotations

import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class TransactionType(str, Enum):
    DEPOSIT = "deposit"
    WITHDRAWAL = "withdrawal"
    FEE_DEDUCTION = "fee_deduction"
    PNL_DISTRIBUTION = "pnl_distribution"


@dataclass(slots=True)
class VaultTransaction:
    """A vault deposit, withdrawal, or fee event."""
    tx_id: str
    tx_type: TransactionType
    depositor_id: str
    amount_usd: float
    shares: float = 0.0
    nav_per_share: float = 0.0
    ts: float = 0.0

    def __post_init__(self) -> None:
        if not self.tx_id:
            self.tx_id = f"VT-{uuid.uuid4().hex[:10]}"
        if self.ts == 0.0:
            self.ts = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tx_id": self.tx_id,
            "tx_type": self.tx_type.value,
            "depositor_id": self.depositor_id,
            "amount_usd": round(self.amount_usd, 2),
            "shares": round(self.shares, 8),
            "nav_per_share": round(self.nav_per_share, 6),
            "ts": self.ts,
        }


@dataclass
class DepositorAccount:
    """Individual depositor's account."""
    depositor_id: str
    shares: float = 0.0
    total_deposited: float = 0.0
    total_withdrawn: float = 0.0
    total_fees_paid: float = 0.0
    entry_nav: float = 1.0
    registered_ts: float = 0.0

    def __post_init__(self) -> None:
        if self.registered_ts == 0.0:
            self.registered_ts = time.time()

    @property
    def unrealized_pnl(self) -> float:
        return 0.0  # Calculated dynamically

    def to_dict(self) -> dict[str, Any]:
        return {
            "depositor_id": self.depositor_id,
            "shares": round(self.shares, 8),
            "total_deposited": round(self.total_deposited, 2),
            "total_withdrawn": round(self.total_withdrawn, 2),
            "total_fees_paid": round(self.total_fees_paid, 2),
            "entry_nav": round(self.entry_nav, 6),
        }


@dataclass(slots=True)
class FeeAccrual:
    """Accumulated fees for a period."""
    period_start: float
    period_end: float
    management_fee_usd: float
    performance_fee_usd: float
    total_fee_usd: float
    aum_usd: float
    return_pct: float
    high_water_mark: float


class NAVCalculator:
    """
    NAV calculator and fee distribution for the vault.

    Tracks Net Asset Value per share, manages deposits/withdrawals,
    and calculates fees with high-water mark protection.

    Parameters:
        initial_nav: Starting NAV per share
        management_fee_annual_pct: Annual management fee (default 2%)
        performance_fee_pct: Performance fee on profits (default 10%)
        min_deposit_usd: Minimum deposit amount
        max_capacity_usd: Maximum vault capacity
        withdrawal_delay_hours: Withdrawal processing delay
    """

    def __init__(
        self,
        initial_nav: float = 1.0,
        management_fee_annual_pct: float = 0.02,
        performance_fee_pct: float = 0.10,
        min_deposit_usd: float = 100.0,
        max_capacity_usd: float = 100_000.0,
        withdrawal_delay_hours: float = 0.0,
    ) -> None:
        self.management_fee_annual = management_fee_annual_pct
        self.performance_fee_pct = performance_fee_pct
        self.min_deposit = min_deposit_usd
        self.max_capacity = max_capacity_usd
        self.withdrawal_delay_hours = withdrawal_delay_hours

        # State
        self._nav_per_share = initial_nav
        self._total_shares = 0.0
        self._total_aum = 0.0
        self._high_water_mark = initial_nav
        self._inception_nav = initial_nav

        self._depositors: dict[str, DepositorAccount] = {}
        self._transactions: list[VaultTransaction] = []
        self._fee_history: list[FeeAccrual] = []
        self._nav_history: list[tuple[float, float]] = []  # (ts, nav)
        self._pending_withdrawals: list[dict[str, Any]] = []

        # Fee tracking
        self._last_fee_calc_ts = time.time()
        self._cumulative_mgmt_fees = 0.0
        self._cumulative_perf_fees = 0.0

    @property
    def nav_per_share(self) -> float:
        return self._nav_per_share

    @property
    def total_aum(self) -> float:
        return self._total_shares * self._nav_per_share

    @property
    def high_water_mark(self) -> float:
        return self._high_water_mark

    @property
    def depositor_count(self) -> int:
        return sum(1 for d in self._depositors.values() if d.shares > 0)

    def update_nav(self, portfolio_value_usd: float) -> float:
        """
        Update NAV based on current portfolio value.

        Called periodically (every minute or on every trade).
        """
        if self._total_shares <= 0:
            return self._nav_per_share

        self._nav_per_share = portfolio_value_usd / self._total_shares
        self._total_aum = portfolio_value_usd
        self._nav_history.append((time.time(), self._nav_per_share))

        if len(self._nav_history) > 10_000:
            self._nav_history = self._nav_history[-5000:]

        return self._nav_per_share

    def process_deposit(
        self,
        depositor_id: str,
        amount_usd: float,
    ) -> VaultTransaction:
        """
        Process a deposit at current NAV.

        Shares = deposit_amount / nav_per_share
        """
        if amount_usd < self.min_deposit:
            raise ValueError(f"Deposit ${amount_usd:.2f} below minimum ${self.min_deposit:.2f}")

        if self._total_aum + amount_usd > self.max_capacity:
            raise ValueError(f"Deposit would exceed vault capacity ${self.max_capacity:.2f}")

        # Calculate shares
        nav = self._nav_per_share if self._nav_per_share > 0 else 1.0
        shares = amount_usd / nav

        # Update depositor account
        if depositor_id not in self._depositors:
            self._depositors[depositor_id] = DepositorAccount(
                depositor_id=depositor_id,
                entry_nav=nav,
            )

        account = self._depositors[depositor_id]
        # Weighted average entry NAV
        if account.shares > 0:
            total_value = account.shares * account.entry_nav + amount_usd
            account.entry_nav = total_value / (account.shares + shares)
        else:
            account.entry_nav = nav

        account.shares += shares
        account.total_deposited += amount_usd

        # Update totals
        self._total_shares += shares
        self._total_aum += amount_usd

        tx = VaultTransaction(
            tx_id="",
            tx_type=TransactionType.DEPOSIT,
            depositor_id=depositor_id,
            amount_usd=amount_usd,
            shares=shares,
            nav_per_share=nav,
        )
        self._transactions.append(tx)

        logger.info(
            "vault_deposit",
            depositor=depositor_id,
            amount=round(amount_usd, 2),
            shares=round(shares, 8),
            nav=round(nav, 6),
        )

        return tx

    def process_withdrawal(
        self,
        depositor_id: str,
        shares: float | None = None,
        amount_usd: float | None = None,
    ) -> VaultTransaction:
        """
        Process a withdrawal at current NAV.

        Can specify either shares or USD amount.
        """
        account = self._depositors.get(depositor_id)
        if not account or account.shares <= 0:
            raise ValueError(f"No account or shares for {depositor_id}")

        nav = self._nav_per_share

        if amount_usd is not None:
            shares_to_redeem = amount_usd / nav if nav > 0 else 0.0
        elif shares is not None:
            shares_to_redeem = shares
        else:
            shares_to_redeem = account.shares  # Full withdrawal

        shares_to_redeem = min(shares_to_redeem, account.shares)
        withdrawal_usd = shares_to_redeem * nav

        # Update account
        account.shares -= shares_to_redeem
        account.total_withdrawn += withdrawal_usd

        # Update totals
        self._total_shares -= shares_to_redeem

        tx = VaultTransaction(
            tx_id="",
            tx_type=TransactionType.WITHDRAWAL,
            depositor_id=depositor_id,
            amount_usd=withdrawal_usd,
            shares=shares_to_redeem,
            nav_per_share=nav,
        )
        self._transactions.append(tx)

        logger.info(
            "vault_withdrawal",
            depositor=depositor_id,
            amount=round(withdrawal_usd, 2),
            shares=round(shares_to_redeem, 8),
        )

        return tx

    def calculate_fees(self) -> FeeAccrual:
        """
        Calculate management and performance fees for the current period.

        Called daily or on-demand.
        """
        now = time.time()
        period_days = (now - self._last_fee_calc_ts) / 86400
        if period_days <= 0:
            period_days = 1.0 / 365

        # Management fee (pro-rated)
        daily_mgmt_rate = self.management_fee_annual / 365
        mgmt_fee = self._total_aum * daily_mgmt_rate * period_days

        # Performance fee (above high-water mark)
        perf_fee = 0.0
        if self._nav_per_share > self._high_water_mark:
            profit_per_share = self._nav_per_share - self._high_water_mark
            total_profit = profit_per_share * self._total_shares
            perf_fee = total_profit * self.performance_fee_pct
            self._high_water_mark = self._nav_per_share

        total_fee = mgmt_fee + perf_fee

        # Deduct fees from NAV
        if total_fee > 0 and self._total_shares > 0:
            self._nav_per_share -= total_fee / self._total_shares

        self._cumulative_mgmt_fees += mgmt_fee
        self._cumulative_perf_fees += perf_fee
        self._last_fee_calc_ts = now

        # Return period
        return_pct = 0.0
        if self._inception_nav > 0:
            return_pct = (self._nav_per_share - self._inception_nav) / self._inception_nav

        accrual = FeeAccrual(
            period_start=now - period_days * 86400,
            period_end=now,
            management_fee_usd=mgmt_fee,
            performance_fee_usd=perf_fee,
            total_fee_usd=total_fee,
            aum_usd=self._total_aum,
            return_pct=return_pct,
            high_water_mark=self._high_water_mark,
        )
        self._fee_history.append(accrual)

        if total_fee > 0.01:
            logger.info(
                "vault_fees",
                mgmt=round(mgmt_fee, 2),
                perf=round(perf_fee, 2),
                total=round(total_fee, 2),
                hwm=round(self._high_water_mark, 6),
            )

        return accrual

    def depositor_pnl(self, depositor_id: str) -> dict[str, Any]:
        """Get PnL for a specific depositor."""
        account = self._depositors.get(depositor_id)
        if not account:
            return {"error": "Unknown depositor"}

        current_value = account.shares * self._nav_per_share
        total_invested = account.total_deposited - account.total_withdrawn
        pnl = current_value - total_invested
        pnl_pct = pnl / total_invested * 100 if total_invested > 0 else 0.0

        return {
            "depositor_id": depositor_id,
            "shares": round(account.shares, 8),
            "current_value_usd": round(current_value, 2),
            "total_deposited": round(account.total_deposited, 2),
            "total_withdrawn": round(account.total_withdrawn, 2),
            "net_invested": round(total_invested, 2),
            "unrealized_pnl_usd": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 2),
            "entry_nav": round(account.entry_nav, 6),
            "current_nav": round(self._nav_per_share, 6),
            "fees_paid": round(account.total_fees_paid, 2),
        }

    def all_depositors(self) -> list[dict[str, Any]]:
        return [self.depositor_pnl(did) for did in self._depositors if self._depositors[did].shares > 0]

    def nav_performance(self) -> dict[str, Any]:
        """Get NAV performance metrics."""
        if len(self._nav_history) < 2:
            return {
                "current_nav": round(self._nav_per_share, 6),
                "inception_nav": round(self._inception_nav, 6),
                "return_pct": 0.0,
            }

        navs = np.array([n for _, n in self._nav_history])
        returns = np.diff(np.log(navs[navs > 0])) if np.any(navs > 0) else np.array([0.0])

        # Drawdown
        cummax = np.maximum.accumulate(navs)
        drawdowns = (navs - cummax) / cummax
        max_dd = float(-np.min(drawdowns)) if len(drawdowns) > 0 else 0.0

        total_return = (self._nav_per_share - self._inception_nav) / self._inception_nav \
            if self._inception_nav > 0 else 0.0

        sharpe = 0.0
        if len(returns) > 10:
            std = float(np.std(returns))
            if std > 0:
                sharpe = float(np.mean(returns) / std * np.sqrt(365))

        return {
            "current_nav": round(self._nav_per_share, 6),
            "inception_nav": round(self._inception_nav, 6),
            "high_water_mark": round(self._high_water_mark, 6),
            "total_return_pct": round(total_return * 100, 2),
            "max_drawdown_pct": round(max_dd * 100, 2),
            "sharpe_ratio": round(sharpe, 4),
            "total_aum_usd": round(self.total_aum, 2),
            "depositor_count": self.depositor_count,
            "total_shares": round(self._total_shares, 8),
            "cumulative_mgmt_fees": round(self._cumulative_mgmt_fees, 2),
            "cumulative_perf_fees": round(self._cumulative_perf_fees, 2),
        }

    def transaction_history(self, n: int = 50) -> list[dict[str, Any]]:
        return [t.to_dict() for t in self._transactions[-n:]]

    def status(self) -> dict[str, Any]:
        return {
            **self.nav_performance(),
            "recent_transactions": self.transaction_history(10),
            "fee_history_count": len(self._fee_history),
        }
