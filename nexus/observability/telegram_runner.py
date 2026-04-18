from __future__ import annotations

import asyncio
import logging

from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from nexus.config import get_settings
from nexus.observability.telegram_condor import TelegramCondorBot

log = logging.getLogger(__name__)


async def _route(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    bot = TelegramCondorBot()
    if update.effective_chat is None:
        return
    if not bot.allowed_chat(update.effective_chat.id):
        await update.effective_message.reply_text("Unauthorized chat.")
        return
    text = update.effective_message.text or ""
    res = await bot.handle(text)
    await update.effective_message.reply_text(res.message if res.ok else f"Error: {res.message}")


def build_application() -> Application:
    s = get_settings()
    if not s.telegram_bot_token:
        raise ValueError("Set NEXUS_TELEGRAM_BOT_TOKEN")
    app = Application.builder().token(s.telegram_bot_token).build()
    app.add_handler(CommandHandler(["status", "pause", "resume", "positions", "pnl"], _route))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, _route))
    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    app = build_application()
    app.run_polling(allowed_updates=Update.ALL_TYPES)


async def main_async() -> None:
    logging.basicConfig(level=logging.INFO)
    app = build_application()
    await app.initialize()
    await app.start()
    await app.updater.start_polling(allowed_updates=Update.ALL_TYPES)
    try:
        await asyncio.Event().wait()
    finally:
        await app.updater.stop()
        await app.stop()
        await app.shutdown()


if __name__ == "__main__":
    main()
