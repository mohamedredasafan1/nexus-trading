import { useEffect, useRef } from "react";
import { type Time, createChart, type IChartApi, type ISeriesApi } from "lightweight-charts";

interface DataPoint {
  time: Time;
  value: number;
}

interface Props {
  data: DataPoint[];
  title?: string;
  color?: string;
  height?: number;
  showVolume?: boolean;
}

export default function PnLCurve({ data, title = "Equity Curve", color = "#a78bfa", height = 280 }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesRef = useRef<ISeriesApi<"Area"> | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;

    const chart = createChart(containerRef.current, {
      height,
      layout: {
        background: { color: "#111119" },
        textColor: "#9ca3af",
      },
      grid: {
        vertLines: { color: "#1e1e2e" },
        horzLines: { color: "#1e1e2e" },
      },
      rightPriceScale: {
        borderColor: "#1e1e2e",
      },
      timeScale: {
        borderColor: "#1e1e2e",
        timeVisible: true,
      },
      crosshair: {
        vertLine: { color: "#4b5563", width: 1, style: 2 },
        horzLine: { color: "#4b5563", width: 1, style: 2 },
      },
    });

    const series = chart.addAreaSeries({
      lineColor: color,
      topColor: `${color}30`,
      bottomColor: `${color}05`,
      lineWidth: 2,
    });

    chartRef.current = chart;
    seriesRef.current = series;

    if (data.length > 0) {
      series.setData(data);
      chart.timeScale().fitContent();
    }

    const resizeObs = new ResizeObserver(() => {
      if (containerRef.current) {
        chart.applyOptions({ width: containerRef.current.clientWidth });
      }
    });
    resizeObs.observe(containerRef.current);

    return () => {
      resizeObs.disconnect();
      chart.remove();
    };
  }, []);

  useEffect(() => {
    if (seriesRef.current && data.length > 0) {
      seriesRef.current.setData(data);
      chartRef.current?.timeScale().fitContent();
    }
  }, [data]);

  return (
    <div className="card">
      <div className="card-title">{title}</div>
      <div ref={containerRef} style={{ width: "100%" }} />
    </div>
  );
}
