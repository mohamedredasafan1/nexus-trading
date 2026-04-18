# NEXUS — Neural Expert Unified System

This repository contains:

1. **`nexus/`** — first-party orchestration (API, MCP tools, agents, quant helpers, runtime).
2. **`external/`** — **vendored upstream GitHub mirrors** (NautilusTrader, TradingAgents, Vibe-Trading, LightRAG, AI-Trader, Mem0, deer-flow, OpenBB, Qlib, VectorBT, Hummingbot, Supermemory) as shallow clones.
3. **`dashboard/`** — React + TradingView Lightweight Charts UI.

## Scale

Run `python scripts/count_lines.py`. With `external/` populated, total tracked text exceeds **4.5M lines** across those trees (far beyond the ~50–60k “glue” estimate in the original essay—the bulk of the system is the upstream codebases you asked to include).

## Bootstrap

```powershell
.\scripts\bootstrap.ps1
```

Then index Vibe-Trading skills into `nexus/skills/base/manifest.json`:

```powershell
.\.venv\Scripts\nexus-skill-index
```

## Run API

```powershell
.\.venv\Scripts\nexus-api
# or: uvicorn nexus.api.server:app --host 0.0.0.0 --port 8000
```

## Session-style performance (historical pair backtest)

Requires `pip install yfinance` (or `pip install -e ".[reports]"`).

```powershell
pip install yfinance
.\.venv\Scripts\Activate.ps1
nexus-paper-report --html paper_session_report.html
start paper_session_report.html
```

If `nexus-paper-report` is not recognized, either activate `.venv` first or run:

`.\.venv\Scripts\nexus-paper-report.exe --html paper_session_report.html`  
or `.\.venv\Scripts\python.exe -m nexus.reports.paper_session --html paper_session_report.html`

With API running: open `http://127.0.0.1:8000/reports/paper-session` (HTML) or `/reports/paper-session.json`.  
Default **`preset=week`**: hourly (or daily fallback) data, **current ISO week** in UTC, 90d tune then week slice, extra metrics + dual charts + execution log.  
Query params: `preset` (`week`|`2y`), `symbol_a`, `symbol_b`, `period`, `tune`, `prefer_positive_pnl`.  
Pin the clock: `$env:NEXUS_REPORT_ASOF='2026-04-12T18:00:00Z'`. Long legacy run: `nexus-paper-report --preset 2y`.

Optional **capital base** for return %: `$env:NEXUS_REPORT_NOTIONAL_USD='500000'` (then read `pnl_vs_assumed_capital_pct` in the JSON / HTML cards).

### $1k capital — three leverage scenarios (plan + week model)

```powershell
.\.venv\Scripts\nexus-1k-report.exe --html capital_1k_report.html
start capital_1k_report.html
```

API: `http://127.0.0.1:8000/reports/capital-1k`  

Combines your **Conservative / Moderate / Aggressive** NET monthly bands, revenue streams, cost band, phase table, and a **week backtest** with **`NEXUS_REPORT_NOTIONAL_USD=1000`** forced for that run (restored after). **Moderate** is marked as the plan’s default “sweet spot.”

## Run Telegram (Condor-style)

Set `NEXUS_TELEGRAM_BOT_TOKEN` (and optionally `NEXUS_TELEGRAM_ALLOWED_CHAT_IDS`).

```powershell
pip install -e ".[telegram]"
nexus-telegram
```

## Mem0 (local, from vendor)

```powershell
pip install -e .\external\mem0
```

`nexus.memory.mem0_client.Mem0Client` imports `Memory` from that checkout (`infer=False` for storage without an extraction LLM).

## Production reality

“Production ready” for live capital still requires **your** Hyperliquid keys, funded infrastructure, OpenBB/Mem0 vector backends, Langfuse host, and hardening. What is **not** placeholder here: the **actual upstream repositories** on disk, the **skill index** over Vibe-Trading’s `SKILL.md` files, **vendor `sys.path` wiring**, **Telegram bot runner**, and **Mem0/LightRAG/MCP tool integration** in `nexus.api.tool_handlers`.

## License

MIT for `nexus/` and this README. Each `external/*` project retains its own license.
