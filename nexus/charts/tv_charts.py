"""TradingView Lightweight Charts — export spread data for TV charting."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nexus.config import get_settings


def generate_tv_chart_html(
    spread: pd.Series,
    z_score: pd.Series | np.ndarray,
    pair_id: str = "ETH-BTC",
    *,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    title: str = "",
    height: int = 500,
) -> str:
    """
    Generate a self-contained HTML file with TradingView Lightweight Charts
    showing the spread and z-score with entry/exit bands.

    Uses: https://github.com/nicou/lightweight-charts (TradingView open-source)
    """
    chart_title = title or f"NEXUS Spread: {pair_id}"

    # Prepare spread data for TV format
    spread_data = []
    z_data = []
    for i, (ts, val) in enumerate(spread.items()):
        ts_unix = int(ts.timestamp()) if hasattr(ts, "timestamp") else int(time.time()) + i
        spread_data.append({"time": ts_unix, "value": round(float(val), 8)})
        z_val = float(z_score.iloc[i]) if not np.isnan(z_score.iloc[i] if hasattr(z_score, 'iloc') else z_score[i]) else 0.0
        z_data.append({"time": ts_unix, "value": round(z_val, 4)})

    # Entry/exit band markers
    upper_entry = [{"time": d["time"], "value": entry_z} for d in z_data]
    lower_entry = [{"time": d["time"], "value": -entry_z} for d in z_data]
    upper_exit = [{"time": d["time"], "value": exit_z} for d in z_data]
    lower_exit = [{"time": d["time"], "value": -exit_z} for d in z_data]
    zero_line = [{"time": d["time"], "value": 0.0} for d in z_data]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{chart_title}</title>
    <script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
    <style>
        body {{ margin: 0; padding: 16px; background: #131722; color: #d1d4dc; font-family: 'Inter', sans-serif; }}
        h2 {{ text-align: center; font-size: 16px; margin: 0 0 8px; color: #787b86; }}
        .chart-container {{ width: 100%; margin-bottom: 16px; border: 1px solid #2a2e39; border-radius: 4px; }}
        .legend {{ text-align: center; font-size: 12px; color: #787b86; margin-top: 4px; }}
    </style>
</head>
<body>
    <h2>📊 {chart_title}</h2>

    <div id="spread-chart" class="chart-container"></div>
    <div class="legend">Spread: log({pair_id.replace('-','/')})</div>

    <div id="zscore-chart" class="chart-container"></div>
    <div class="legend">Z-Score | Entry: ±{entry_z} | Exit: ±{exit_z}</div>

    <script>
        // ── Spread Chart ──
        const spreadChart = LightweightCharts.createChart(
            document.getElementById('spread-chart'),
            {{
                width: document.body.clientWidth - 32,
                height: {height},
                layout: {{ background: {{ color: '#131722' }}, textColor: '#d1d4dc' }},
                grid: {{ vertLines: {{ color: '#1e222d' }}, horzLines: {{ color: '#1e222d' }} }},
                crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
                timeScale: {{ borderColor: '#2a2e39', timeVisible: true }},
                rightPriceScale: {{ borderColor: '#2a2e39' }},
            }}
        );
        const spreadLine = spreadChart.addLineSeries({{
            color: '#2196F3',
            lineWidth: 2,
            title: 'Spread',
        }});
        spreadLine.setData({json.dumps(spread_data)});

        // ── Z-Score Chart ──
        const zChart = LightweightCharts.createChart(
            document.getElementById('zscore-chart'),
            {{
                width: document.body.clientWidth - 32,
                height: {height},
                layout: {{ background: {{ color: '#131722' }}, textColor: '#d1d4dc' }},
                grid: {{ vertLines: {{ color: '#1e222d' }}, horzLines: {{ color: '#1e222d' }} }},
                crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
                timeScale: {{ borderColor: '#2a2e39', timeVisible: true }},
                rightPriceScale: {{ borderColor: '#2a2e39' }},
            }}
        );

        const zLine = zChart.addLineSeries({{
            color: '#E040FB',
            lineWidth: 2,
            title: 'Z-Score',
        }});
        zLine.setData({json.dumps(z_data)});

        // Entry bands (±entry_z)
        const upperEntry = zChart.addLineSeries({{
            color: '#FF5252',
            lineWidth: 1,
            lineStyle: LightweightCharts.LineStyle.Dashed,
            title: '+Entry',
        }});
        upperEntry.setData({json.dumps(upper_entry)});

        const lowerEntry = zChart.addLineSeries({{
            color: '#4CAF50',
            lineWidth: 1,
            lineStyle: LightweightCharts.LineStyle.Dashed,
            title: '-Entry',
        }});
        lowerEntry.setData({json.dumps(lower_entry)});

        // Exit bands (±exit_z)
        const upperExit = zChart.addLineSeries({{
            color: '#FFC107',
            lineWidth: 1,
            lineStyle: LightweightCharts.LineStyle.Dotted,
            title: '+Exit',
        }});
        upperExit.setData({json.dumps(upper_exit)});

        const lowerExit = zChart.addLineSeries({{
            color: '#FFC107',
            lineWidth: 1,
            lineStyle: LightweightCharts.LineStyle.Dotted,
            title: '-Exit',
        }});
        lowerExit.setData({json.dumps(lower_exit)});

        // Zero line
        const zeroLine = zChart.addLineSeries({{
            color: '#787b86',
            lineWidth: 1,
            lineStyle: LightweightCharts.LineStyle.Solid,
        }});
        zeroLine.setData({json.dumps(zero_line)});

        // Sync chart scrolling
        spreadChart.timeScale().subscribeVisibleLogicalRangeChange((range) => {{
            if (range) zChart.timeScale().setVisibleLogicalRange(range);
        }});
        zChart.timeScale().subscribeVisibleLogicalRangeChange((range) => {{
            if (range) spreadChart.timeScale().setVisibleLogicalRange(range);
        }});

        // Resize handler
        window.addEventListener('resize', () => {{
            const w = document.body.clientWidth - 32;
            spreadChart.applyOptions({{ width: w }});
            zChart.applyOptions({{ width: w }});
        }});
    </script>
</body>
</html>"""
    return html


def export_tv_chart(
    spread: pd.Series,
    z_score: pd.Series | np.ndarray,
    pair_id: str = "ETH-BTC",
    output_path: str | Path | None = None,
    **kwargs: Any,
) -> Path:
    """Generate and save TV chart HTML file."""
    html = generate_tv_chart_html(spread, z_score, pair_id, **kwargs)
    path = Path(output_path) if output_path else Path(f"nexus_chart_{pair_id}_{int(time.time())}.html")
    path.write_text(html, encoding="utf-8")
    return path


def export_pine_script(
    pair_a: str,
    pair_b: str,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    lookback: int = 60,
) -> str:
    """Generate TradingView Pine Script for the spread strategy."""
    return f"""//@version=5
strategy("NEXUS Spread: {pair_a}/{pair_b}", overlay=false, margin_long=100, margin_short=100)

// ── Parameters ──
lookback = input.int({lookback}, "Z-Score Lookback")
entry_z = input.float({entry_z}, "Entry Z-Score")
exit_z = input.float({exit_z}, "Exit Z-Score")

// ── Spread ──
// Note: In TV, load as {pair_a}/{pair_b} ratio chart
spread = math.log(close)
spread_mean = ta.sma(spread, lookback)
spread_std = ta.stdev(spread, lookback)
z_score = (spread - spread_mean) / (spread_std + 1e-12)

// ── Visualization ──
plot(z_score, "Z-Score", color=color.purple, linewidth=2)
hline({entry_z}, "Upper Entry", color=color.red, linestyle=hline.style_dashed)
hline(-{entry_z}, "Lower Entry", color=color.green, linestyle=hline.style_dashed)
hline({exit_z}, "Upper Exit", color=color.orange, linestyle=hline.style_dotted)
hline(-{exit_z}, "Lower Exit", color=color.orange, linestyle=hline.style_dotted)
hline(0, "Zero", color=color.gray)

// ── Signals ──
bgcolor(z_score > entry_z ? color.new(color.red, 90) : z_score < -entry_z ? color.new(color.green, 90) : na)

// ── Strategy ──
if z_score > entry_z and strategy.position_size == 0
    strategy.entry("Short Spread", strategy.short)
if z_score < -entry_z and strategy.position_size == 0
    strategy.entry("Long Spread", strategy.long)
if math.abs(z_score) < exit_z and strategy.position_size != 0
    strategy.close_all("Mean Reversion Exit")
"""
