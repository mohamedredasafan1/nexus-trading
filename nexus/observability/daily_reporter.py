"""Daily reporter — automated daily PnL, risk, and agent performance reports.

Generates:
- Daily PnL summary with equity curve
- Per-pair trade breakdown
- Regime distribution and performance
- Agent accuracy and calibration metrics
- Risk metrics (drawdown, circuit breaker triggers)
- Text (Telegram), HTML (email), and JSON (API) formats

Scheduled by the trading worker at market close or configurable time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import structlog

from nexus.config import get_settings
from nexus.runtime.state import runtime_state

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class DailyReportData:
    """Structured data for a single day's report."""
    date: str = ""
    # P&L
    pnl_usd: float = 0.0
    pnl_pct: float = 0.0
    equity_start: float = 0.0
    equity_end: float = 0.0
    equity_peak: float = 0.0
    drawdown_pct: float = 0.0
    drawdown_peak_pct: float = 0.0
    # Trades
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    avg_win_usd: float = 0.0
    avg_loss_usd: float = 0.0
    best_trade_usd: float = 0.0
    worst_trade_usd: float = 0.0
    total_commission: float = 0.0
    # Pairs
    pairs_traded: list[str] = field(default_factory=list)
    pair_pnl: dict[str, float] = field(default_factory=dict)
    open_pairs_eod: int = 0
    # Regime
    regime_distribution: dict[str, float] = field(default_factory=dict)
    regime_changes: int = 0
    dominant_regime: str = "unknown"
    # Agent performance
    agent_accuracy: dict[str, float] = field(default_factory=dict)
    agent_run_count: int = 0
    llm_calls: int = 0
    llm_cost_usd: float = 0.0
    consensus_rate: float = 0.0
    veto_count: int = 0
    # Risk
    circuit_breaker_triggered: bool = False
    circuit_breaker_reason: str = ""
    max_position_exposure: float = 0.0
    avg_leverage: float = 0.0
    # Funding
    funding_earned_usd: float = 0.0
    funding_paid_usd: float = 0.0
    net_funding_usd: float = 0.0

    def __post_init__(self) -> None:
        if not self.date:
            self.date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    @property
    def profit_factor(self) -> float:
        gross_profit = self.avg_win_usd * self.winning_trades
        gross_loss = abs(self.avg_loss_usd) * self.losing_trades
        return gross_profit / gross_loss if gross_loss > 0 else float("inf") if gross_profit > 0 else 0.0

    @property
    def net_pnl(self) -> float:
        return self.pnl_usd - self.total_commission

    def to_dict(self) -> dict[str, Any]:
        return {
            "date": self.date,
            "pnl_usd": round(self.pnl_usd, 2),
            "pnl_pct": round(self.pnl_pct, 3),
            "equity_end": round(self.equity_end, 2),
            "drawdown_pct": round(self.drawdown_pct, 3),
            "total_trades": self.total_trades,
            "win_rate": round(self.win_rate, 3),
            "profit_factor": round(self.profit_factor, 2),
            "pairs_traded": self.pairs_traded,
            "pair_pnl": {k: round(v, 2) for k, v in self.pair_pnl.items()},
            "dominant_regime": self.dominant_regime,
            "agent_run_count": self.agent_run_count,
            "llm_cost_usd": round(self.llm_cost_usd, 4),
            "net_funding_usd": round(self.net_funding_usd, 4),
            "circuit_breaker_triggered": self.circuit_breaker_triggered,
        }


class DailyReporter:
    """
    Generates daily reports in multiple formats.

    Usage:
        reporter = DailyReporter()
        data = reporter.collect_data()
        text = reporter.format_telegram(data)
        html = reporter.format_html(data)
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._report_history: list[DailyReportData] = []

    def collect_data(self) -> DailyReportData:
        """Collect today's data from runtime state."""
        snap = runtime_state.snapshot()
        data = DailyReportData()

        # P&L
        data.pnl_usd = snap.get("pnl_usd_day", 0.0)
        data.equity_end = snap.get("equity_usd", 1000.0)
        data.equity_peak = snap.get("equity_peak_usd", 1000.0)
        data.drawdown_pct = snap.get("drawdown_pct", 0.0)
        data.equity_start = data.equity_end - data.pnl_usd
        data.pnl_pct = (data.pnl_usd / data.equity_start * 100) if data.equity_start > 0 else 0.0

        # Trades
        data.total_trades = snap.get("total_trades", 0)
        data.winning_trades = snap.get("total_wins", 0)
        data.losing_trades = data.total_trades - data.winning_trades
        data.win_rate = snap.get("win_rate", 0.0)
        data.total_commission = snap.get("total_commission_usd", 0.0)

        # Pairs
        data.open_pairs_eod = snap.get("open_pairs", 0)
        spread_states = snap.get("spread_states", {})
        if isinstance(spread_states, dict):
            data.pairs_traded = list(spread_states.keys())

        # Regime
        data.dominant_regime = snap.get("current_regime", "unknown")

        # Agents
        data.agent_run_count = snap.get("agent_run_count", 0)
        data.llm_calls = snap.get("llm_calls_today", 0)
        data.llm_cost_usd = snap.get("llm_cost_today_usd", 0.0)

        # Risk
        data.circuit_breaker_triggered = snap.get("circuit_breaker_active", False)
        data.circuit_breaker_reason = snap.get("circuit_breaker_reason", "")

        return data

    def format_telegram(self, data: DailyReportData) -> str:
        """Format report for Telegram (plain text with emoji-free formatting)."""
        pnl_sign = "+" if data.pnl_usd >= 0 else ""
        status = "PROFIT" if data.pnl_usd >= 0 else "LOSS"

        lines = [
            f"=== NEXUS Daily Report [{data.date}] ===",
            f"Status: {status}",
            "",
            "-- P&L --",
            f"  Daily:     {pnl_sign}${data.pnl_usd:.2f} ({pnl_sign}{data.pnl_pct:.2f}%)",
            f"  Net (fees): {pnl_sign}${data.net_pnl:.2f}",
            f"  Equity:    ${data.equity_end:.2f}",
            f"  Peak:      ${data.equity_peak:.2f}",
            f"  Drawdown:  {data.drawdown_pct:.2f}%",
            "",
            "-- Trades --",
            f"  Total:     {data.total_trades}",
            f"  Win/Loss:  {data.winning_trades}/{data.losing_trades}",
            f"  Win Rate:  {data.win_rate*100:.1f}%",
            f"  PF:        {data.profit_factor:.2f}",
            f"  Commission:${data.total_commission:.2f}",
        ]

        if data.pairs_traded:
            lines.append("")
            lines.append("-- Pairs --")
            for pair_id in data.pairs_traded[:5]:
                pair_pnl = data.pair_pnl.get(pair_id, 0.0)
                lines.append(f"  {pair_id}: ${pair_pnl:+.2f}")
            lines.append(f"  Open EOD: {data.open_pairs_eod}")

        lines.extend([
            "",
            "-- Market --",
            f"  Regime:    {data.dominant_regime}",
            f"  Changes:   {data.regime_changes}",
            "",
            "-- Agents --",
            f"  Runs:      {data.agent_run_count}",
            f"  LLM Calls: {data.llm_calls}",
            f"  LLM Cost:  ${data.llm_cost_usd:.4f}",
            f"  Vetoes:    {data.veto_count}",
        ])

        if data.net_funding_usd != 0:
            lines.extend([
                "",
                "-- Funding --",
                f"  Net:       ${data.net_funding_usd:+.4f}",
            ])

        if data.circuit_breaker_triggered:
            lines.extend([
                "",
                f"!! CIRCUIT BREAKER: {data.circuit_breaker_reason}",
            ])

        lines.append("")
        lines.append("=== End Report ===")
        return "\n".join(lines)

    def format_html(self, data: DailyReportData) -> str:
        """Format report as HTML for email or dashboard."""
        pnl_color = "#22c55e" if data.pnl_usd >= 0 else "#ef4444"
        pnl_sign = "+" if data.pnl_usd >= 0 else ""

        pair_rows = ""
        for pair_id in data.pairs_traded[:10]:
            pair_pnl = data.pair_pnl.get(pair_id, 0.0)
            color = "#22c55e" if pair_pnl >= 0 else "#ef4444"
            pair_rows += f"<tr><td>{pair_id}</td><td style='color:{color}'>${pair_pnl:+.2f}</td></tr>"

        html = f"""
<!DOCTYPE html>
<html>
<head><style>
body {{ font-family: 'SF Mono', monospace; background: #0a0a0a; color: #e5e5e5; padding: 20px; }}
h1 {{ color: #a78bfa; border-bottom: 1px solid #333; padding-bottom: 10px; }}
h2 {{ color: #818cf8; margin-top: 24px; }}
.metric {{ display: inline-block; min-width: 200px; margin: 8px 16px 8px 0; }}
.metric .label {{ color: #9ca3af; font-size: 12px; text-transform: uppercase; }}
.metric .value {{ font-size: 24px; font-weight: bold; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 8px; }}
th, td {{ text-align: left; padding: 6px 12px; border-bottom: 1px solid #222; }}
th {{ color: #9ca3af; font-size: 12px; text-transform: uppercase; }}
.warning {{ background: #451a03; border: 1px solid #92400e; padding: 12px; border-radius: 8px; margin-top: 16px; }}
</style></head>
<body>
<h1>NEXUS Daily Report &mdash; {data.date}</h1>

<h2>Performance</h2>
<div class="metric">
  <div class="label">Daily P&amp;L</div>
  <div class="value" style="color:{pnl_color}">{pnl_sign}${data.pnl_usd:.2f}</div>
</div>
<div class="metric">
  <div class="label">Return</div>
  <div class="value" style="color:{pnl_color}">{pnl_sign}{data.pnl_pct:.2f}%</div>
</div>
<div class="metric">
  <div class="label">Equity</div>
  <div class="value">${data.equity_end:.2f}</div>
</div>
<div class="metric">
  <div class="label">Drawdown</div>
  <div class="value" style="color:{'#ef4444' if data.drawdown_pct > 3 else '#e5e5e5'}">{data.drawdown_pct:.2f}%</div>
</div>

<h2>Trades</h2>
<div class="metric">
  <div class="label">Total</div>
  <div class="value">{data.total_trades}</div>
</div>
<div class="metric">
  <div class="label">Win Rate</div>
  <div class="value">{data.win_rate*100:.1f}%</div>
</div>
<div class="metric">
  <div class="label">Profit Factor</div>
  <div class="value">{data.profit_factor:.2f}</div>
</div>
<div class="metric">
  <div class="label">Commission</div>
  <div class="value">${data.total_commission:.2f}</div>
</div>

<h2>Pairs</h2>
<table>
<tr><th>Pair</th><th>P&amp;L</th></tr>
{pair_rows}
</table>
<p>Open pairs at EOD: {data.open_pairs_eod}</p>

<h2>Market Regime</h2>
<p>Dominant regime: <strong>{data.dominant_regime}</strong> | Regime changes: {data.regime_changes}</p>

<h2>Agents</h2>
<div class="metric">
  <div class="label">Agent Runs</div>
  <div class="value">{data.agent_run_count}</div>
</div>
<div class="metric">
  <div class="label">LLM Cost</div>
  <div class="value">${data.llm_cost_usd:.4f}</div>
</div>
<div class="metric">
  <div class="label">Risk Vetoes</div>
  <div class="value">{data.veto_count}</div>
</div>

{"<div class='warning'><strong>CIRCUIT BREAKER TRIGGERED:</strong> " + data.circuit_breaker_reason + "</div>" if data.circuit_breaker_triggered else ""}

<p style="color:#6b7280;margin-top:32px;font-size:12px;">
Generated by NEXUS Trading Engine v1.0.0
</p>
</body>
</html>"""
        return html

    def format_json(self, data: DailyReportData) -> dict[str, Any]:
        """Format report as JSON for API consumption."""
        return data.to_dict()

    # ── Report Lifecycle ──────────────────────────────────────────────────────

    async def generate_and_send(self) -> DailyReportData:
        """Generate today's report and send via configured channels."""
        data = self.collect_data()
        self._report_history.append(data)

        # Send via Telegram if configured
        if self._settings.has_telegram:
            text = self.format_telegram(data)
            await self._send_telegram(text)

        logger.info(
            "daily_report_generated",
            date=data.date,
            pnl=data.pnl_usd,
            trades=data.total_trades,
            win_rate=data.win_rate,
        )
        return data

    async def _send_telegram(self, text: str) -> None:
        """Send report to Telegram via the Condor bot."""
        try:
            from nexus.observability.telegram_condor import TelegramCondor
            condor = TelegramCondor()
            await condor.send_alert(text)
        except Exception as e:
            logger.warning("telegram_report_send_error", error=str(e))

    # ── Historical Queries ────────────────────────────────────────────────────

    def get_weekly_summary(self) -> dict[str, Any]:
        """Aggregate last 7 days of reports."""
        recent = self._report_history[-7:]
        if not recent:
            return {"days": 0}

        total_pnl = sum(d.pnl_usd for d in recent)
        total_trades = sum(d.total_trades for d in recent)
        total_wins = sum(d.winning_trades for d in recent)
        total_cost = sum(d.llm_cost_usd for d in recent)
        winning_days = sum(1 for d in recent if d.pnl_usd > 0)

        return {
            "days": len(recent),
            "total_pnl_usd": round(total_pnl, 2),
            "avg_daily_pnl": round(total_pnl / len(recent), 2),
            "total_trades": total_trades,
            "win_rate": round(total_wins / total_trades, 3) if total_trades > 0 else 0.0,
            "winning_days": winning_days,
            "losing_days": len(recent) - winning_days,
            "total_llm_cost": round(total_cost, 4),
            "equity_start": round(recent[0].equity_start, 2),
            "equity_end": round(recent[-1].equity_end, 2),
            "max_drawdown": round(max(d.drawdown_pct for d in recent), 3),
        }

    def get_equity_curve(self) -> list[dict[str, Any]]:
        """Get equity curve data points from report history."""
        return [
            {
                "date": d.date,
                "equity": round(d.equity_end, 2),
                "pnl": round(d.pnl_usd, 2),
                "drawdown": round(d.drawdown_pct, 3),
            }
            for d in self._report_history
        ]

    @property
    def report_count(self) -> int:
        return len(self._report_history)
