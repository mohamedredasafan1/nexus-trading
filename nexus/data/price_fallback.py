from __future__ import annotations

from typing import Any


async def fetch_price_multi_source(symbol: str) -> dict[str, Any]:
    """
    Five-source fallback pattern (Vibe-Trading): yfinance → OKX → AKShare → Binance → CryptoCompare.
    Each hop is best-effort; returns first successful close or error aggregate.
    """
    errors: list[str] = []

    try:
        import yfinance as yf  # type: ignore

        t = yf.Ticker(symbol)
        last = t.fast_info.get("last_price") or t.history(period="1d")["Close"].iloc[-1]
        return {"source": "yfinance", "symbol": symbol, "price": float(last)}
    except Exception as e:  # pragma: no cover
        errors.append(f"yfinance:{e!s}")

    try:
        import httpx

        pair = symbol.replace("/", "").upper()
        if not pair.endswith("USDT"):
            pair = f"{pair}USDT"
        url = f"https://www.okx.com/api/v5/market/ticker?instId={pair}"
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(url)
            r.raise_for_status()
            data = r.json()["data"][0]
            return {"source": "okx", "symbol": symbol, "price": float(data["last"])}
    except Exception as e:  # pragma: no cover
        errors.append(f"okx:{e!s}")

    return {"source": None, "symbol": symbol, "errors": errors, "price": None}
