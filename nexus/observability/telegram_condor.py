"""Telegram Condor — full command-based control center for NEXUS."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import structlog

from nexus.config import get_settings
from nexus.runtime.state import runtime_state

logger = structlog.get_logger(__name__)


class TelegramCondor:
    """
    Telegram-native control center (Hummingbot pattern).
    Commands: /status, /pause, /resume, /positions, /pnl, /pairs,
              /regime, /risk, /report, /halt, /restart
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._bot: Any = None
        self._running = False
        self._allowed_chats: set[int] = set()
        self._command_handlers: dict[str, Any] = {}

        # Parse allowed chat IDs
        for cid in self._settings.telegram_allowed_chat_ids.split(","):
            cid = cid.strip()
            if cid:
                try:
                    self._allowed_chats.add(int(cid))
                except ValueError:
                    pass

    async def start(self) -> None:
        """Start the Telegram bot."""
        if not self._settings.has_telegram:
            logger.info("telegram_disabled_no_token")
            return

        try:
            from telegram import Update
            from telegram.ext import (
                ApplicationBuilder, CommandHandler, ContextTypes,
            )

            app = ApplicationBuilder().token(self._settings.telegram_bot_token).build()

            # Register commands
            app.add_handler(CommandHandler("start", self._cmd_start))
            app.add_handler(CommandHandler("status", self._cmd_status))
            app.add_handler(CommandHandler("pause", self._cmd_pause))
            app.add_handler(CommandHandler("resume", self._cmd_resume))
            app.add_handler(CommandHandler("positions", self._cmd_positions))
            app.add_handler(CommandHandler("pnl", self._cmd_pnl))
            app.add_handler(CommandHandler("pairs", self._cmd_pairs))
            app.add_handler(CommandHandler("regime", self._cmd_regime))
            app.add_handler(CommandHandler("risk", self._cmd_risk))
            app.add_handler(CommandHandler("report", self._cmd_report))
            app.add_handler(CommandHandler("halt", self._cmd_halt))
            app.add_handler(CommandHandler("restart", self._cmd_restart))

            self._bot = app
            self._running = True
            logger.info("telegram_condor_started")

            await app.initialize()
            await app.start()
            await app.updater.start_polling()

        except ImportError:
            logger.warning("telegram_not_installed")
        except Exception as e:
            logger.error("telegram_start_failed", error=str(e))

    async def stop(self) -> None:
        self._running = False
        if self._bot:
            try:
                await self._bot.updater.stop()
                await self._bot.stop()
                await self._bot.shutdown()
            except Exception:
                pass

    def _is_authorized(self, chat_id: int) -> bool:
        if not self._allowed_chats:
            return True  # No restriction if no IDs configured
        return chat_id in self._allowed_chats

    async def _cmd_start(self, update: Any, context: Any) -> None:
        if not self._is_authorized(update.effective_chat.id):
            return
        await update.message.reply_text(
            "🤖 *NEXUS Condor v1.0*\n\n"
            "Commands:\n"
            "/status — System status\n"
            "/pause — Pause trading\n"
            "/resume — Resume trading\n"
            "/positions — Open positions\n"
            "/pnl — P&L summary\n"
            "/pairs — Active pairs\n"
            "/regime — Current regime\n"
            "/risk — Risk metrics\n"
            "/report — Daily report\n"
            "/halt — Emergency halt\n"
            "/restart — Reset circuit breaker",
            parse_mode="Markdown",
        )

    async def _cmd_status(self, update: Any, context: Any) -> None:
        if not self._is_authorized(update.effective_chat.id):
            return
        snap = runtime_state.snapshot()
        status = "🟢 RUNNING" if snap["system_running"] else "🔴 STOPPED"
        paused = "⏸️ PAUSED" if snap["trading_paused"] else "▶️ ACTIVE"
        cb = "🚨 ACTIVE" if snap["circuit_breaker_active"] else "✅ OK"

        msg = (
            f"*NEXUS Status*\n\n"
            f"System: {status}\n"
            f"Trading: {paused}\n"
            f"Circuit Breaker: {cb}\n"
            f"Regime: {snap['current_regime']}\n"
            f"Open Pairs: {snap['open_pairs']}\n"
            f"Equity: ${snap['equity_usd']:,.2f}\n"
            f"Daily P&L: ${snap['pnl_usd_day']:+,.2f}\n"
            f"Total P&L: ${snap['pnl_usd_total']:+,.2f}\n"
            f"Drawdown: {snap['drawdown_pct']:.2%}\n"
            f"Agent Runs: {snap['agent_run_count']}\n"
            f"LLM Cost Today: ${snap['llm_cost_today_usd']:.2f}\n"
            f"Win Rate: {snap['win_rate']:.1%}"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

    async def _cmd_pause(self, update: Any, context: Any) -> None:
        if not self._is_authorized(update.effective_chat.id):
            return
        runtime_state.set_paused(True)
        await update.message.reply_text("⏸️ Trading PAUSED. Use /resume to resume.")

    async def _cmd_resume(self, update: Any, context: Any) -> None:
        if not self._is_authorized(update.effective_chat.id):
            return
        runtime_state.set_paused(False)
        await update.message.reply_text("▶️ Trading RESUMED.")

    async def _cmd_positions(self, update: Any, context: Any) -> None:
        if not self._is_authorized(update.effective_chat.id):
            return
        snap = runtime_state.snapshot()
        positions = snap.get("positions", [])
        if not positions:
            await update.message.reply_text("📊 No open positions.")
            return

        lines = ["*Open Positions*\n"]
        for pos in positions:
            side_emoji = "🟢" if pos.get("side") == "long" else "🔴"
            lines.append(
                f"{side_emoji} {pos.get('instrument_id', '?')}\n"
                f"   Qty: {pos.get('quantity', 0):.4f}\n"
                f"   Entry: ${pos.get('entry_price', 0):,.2f}\n"
                f"   PnL: ${pos.get('total_pnl', 0):+,.2f}"
            )
        await update.message.reply_text("\n".join(lines), parse_mode="Markdown")

    async def _cmd_pnl(self, update: Any, context: Any) -> None:
        if not self._is_authorized(update.effective_chat.id):
            return
        snap = runtime_state.snapshot()
        pnl_emoji = "📈" if snap["pnl_usd_total"] >= 0 else "📉"
        msg = (
            f"*{pnl_emoji} P&L Summary*\n\n"
            f"Daily: ${snap['pnl_usd_day']:+,.2f} ({snap['daily_pnl_pct']:+.2%})\n"
            f"Total: ${snap['pnl_usd_total']:+,.2f}\n"
            f"Equity: ${snap['equity_usd']:,.2f}\n"
            f"Peak: ${snap['equity_peak_usd']:,.2f}\n"
            f"Drawdown: {snap['drawdown_pct']:.2%}\n"
            f"Trades: {snap['total_trades']} (W: {snap['total_wins']})\n"
            f"Commission: ${snap['total_commission_usd']:,.2f}"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

    async def _cmd_pairs(self, update: Any, context: Any) -> None:
        if not self._is_authorized(update.effective_chat.id):
            return
        snap = runtime_state.snapshot()
        spreads = snap.get("spread_states", {})
        if not spreads:
            await update.message.reply_text("📊 No active pairs.")
            return

        lines = ["*Active Pairs*\n"]
        for pid, state in spreads.items():
            z = state.get("z_score", 0)
            z_emoji = "🔥" if abs(z) > 2 else "😐" if abs(z) < 0.5 else "📊"
            lines.append(
                f"{z_emoji} *{pid}*\n"
                f"   Z: {z:+.3f} | HR: {state.get('hedge_ratio', 1):.4f}\n"
                f"   A: ${state.get('price_a', 0):,.2f} | B: ${state.get('price_b', 0):,.2f}"
            )
        await update.message.reply_text("\n".join(lines), parse_mode="Markdown")

    async def _cmd_regime(self, update: Any, context: Any) -> None:
        if not self._is_authorized(update.effective_chat.id):
            return
        snap = runtime_state.snapshot()
        regime = snap["current_regime"]
        regime_emoji = {"mean_reverting": "🔄", "trending": "📈", "chaotic": "🌪️"}.get(regime, "❓")
        msg = (
            f"*{regime_emoji} Current Regime: {regime}*\n"
            f"Confidence: {snap['regime_confidence']:.2f}\n"
            f"Last Agent Run: {time.time() - snap['last_agent_run_ts']:.0f}s ago"
            if snap['last_agent_run_ts'] > 0 else f"No agent runs yet"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

    async def _cmd_risk(self, update: Any, context: Any) -> None:
        if not self._is_authorized(update.effective_chat.id):
            return
        snap = runtime_state.snapshot()
        cb_status = "🚨 ACTIVE" if snap["circuit_breaker_active"] else "✅ CLEAR"
        msg = (
            f"*⚠️ Risk Dashboard*\n\n"
            f"Circuit Breaker: {cb_status}\n"
            f"Reason: {snap.get('circuit_breaker_reason', 'N/A')}\n"
            f"Daily Loss Halt: {'YES' if snap['daily_loss_halt'] else 'NO'}\n"
            f"Drawdown: {snap['drawdown_pct']:.2%}\n"
            f"Open Pairs: {snap['open_pairs']}\n"
            f"LLM Calls Today: {snap['llm_calls_today']}\n"
            f"LLM Cost: ${snap['llm_cost_today_usd']:.2f}"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

    async def _cmd_report(self, update: Any, context: Any) -> None:
        if not self._is_authorized(update.effective_chat.id):
            return
        snap = runtime_state.snapshot()
        uptime = time.time() - snap["ts_started"] if snap["ts_started"] > 0 else 0
        hours = uptime / 3600

        msg = (
            f"*📋 NEXUS Daily Report*\n\n"
            f"Uptime: {hours:.1f}h\n"
            f"Equity: ${snap['equity_usd']:,.2f}\n"
            f"P&L Today: ${snap['pnl_usd_day']:+,.2f}\n"
            f"P&L Total: ${snap['pnl_usd_total']:+,.2f}\n"
            f"Max DD: {snap['drawdown_pct']:.2%}\n"
            f"Trades: {snap['total_trades']} | Wins: {snap['total_wins']}\n"
            f"Win Rate: {snap['win_rate']:.1%}\n"
            f"Regime: {snap['current_regime']}\n"
            f"Agent Cycles: {snap['agent_run_count']}\n"
            f"LLM Spend: ${snap['llm_cost_today_usd']:.2f}\n"
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

    async def _cmd_halt(self, update: Any, context: Any) -> None:
        if not self._is_authorized(update.effective_chat.id):
            return
        runtime_state.trigger_circuit_breaker("telegram_emergency", cooldown_seconds=7200)
        runtime_state.set_paused(True)
        await update.message.reply_text("🚨 EMERGENCY HALT activated. All trading stopped for 2 hours.")

    async def _cmd_restart(self, update: Any, context: Any) -> None:
        if not self._is_authorized(update.effective_chat.id):
            return
        runtime_state.circuit_breaker_active = False
        runtime_state.circuit_breaker_reason = ""
        runtime_state.daily_loss_halt = False
        runtime_state.set_paused(False)
        await update.message.reply_text("✅ Circuit breaker reset. Trading resumed.")

    # ── Proactive Alerts ─────────────────────────────────────────────────────

    async def send_alert(self, message: str, chat_id: int | None = None) -> None:
        """Send a proactive alert to the configured channel."""
        if not self._bot or not self._settings.has_telegram:
            return

        target = chat_id
        if not target and self._settings.telegram_daily_report_channel:
            try:
                target = int(self._settings.telegram_daily_report_channel)
            except ValueError:
                return
        if not target and self._allowed_chats:
            target = list(self._allowed_chats)[0]
        if not target:
            return

        try:
            await self._bot.bot.send_message(
                chat_id=target,
                text=message,
                parse_mode="Markdown",
            )
        except Exception as e:
            logger.error("telegram_alert_failed", error=str(e))

    async def send_circuit_breaker_alert(self, reason: str) -> None:
        """Send circuit breaker alert."""
        if self._settings.telegram_alert_on_circuit_breaker:
            await self.send_alert(
                f"🚨 *CIRCUIT BREAKER TRIGGERED*\n\nReason: {reason}\n"
                f"Trading has been paused automatically."
            )

    async def send_daily_report(self) -> None:
        """Auto-send daily report at configured time."""
        snap = runtime_state.snapshot()
        report = (
            f"📋 *NEXUS Daily Report*\n\n"
            f"💰 P&L: ${snap['pnl_usd_day']:+,.2f}\n"
            f"📊 Equity: ${snap['equity_usd']:,.2f}\n"
            f"📉 Drawdown: {snap['drawdown_pct']:.2%}\n"
            f"🏆 Win Rate: {snap['win_rate']:.1%}\n"
            f"🤖 Agent Cycles: {snap['agent_run_count']}\n"
            f"💸 LLM Cost: ${snap['llm_cost_today_usd']:.2f}"
        )
        await self.send_alert(report)
