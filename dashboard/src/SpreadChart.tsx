import { type Time, createChart } from "lightweight-charts";
import { useEffect, useRef } from "react";

export default function SpreadChart() {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!ref.current) return;
    const chart = createChart(ref.current, {
      height: 320,
      layout: { background: { color: "#0f172a" }, textColor: "#e2e8f0" },
    });
    const series = chart.addLineSeries({ color: "#38bdf8", lineWidth: 2 });
    const now = Math.floor(Date.now() / 1000);
    series.setData(
      Array.from({ length: 120 }, (_, i) => ({
        time: (now - (120 - i) * 60) as Time,
        value: Math.sin(i / 7) * 0.8 + (i / 120) * 0.2,
      })),
    );
    return () => chart.remove();
  }, []);

  return (
    <section>
      <h2>Spread & z-score</h2>
      <div ref={ref} style={{ width: "100%" }} />
    </section>
  );
}
