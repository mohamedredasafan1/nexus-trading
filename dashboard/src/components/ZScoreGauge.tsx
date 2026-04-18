interface Props {
  label: string;
  value: number;
  min?: number;
  max?: number;
  entryThreshold?: number;
  exitThreshold?: number;
  pairId?: string;
}

export default function ZScoreGauge({
  label,
  value,
  min = -4,
  max = 4,
  entryThreshold = 2.0,
  exitThreshold = 0.5,
  pairId,
}: Props) {
  const range = max - min;
  const pct = Math.max(0, Math.min(100, ((value - min) / range) * 100));
  const midPct = ((0 - min) / range) * 100;

  const color =
    Math.abs(value) > entryThreshold
      ? value > 0
        ? "#ef4444"
        : "#22c55e"
      : Math.abs(value) > exitThreshold
        ? "#eab308"
        : "#6b7280";

  return (
    <div className="card" style={{ textAlign: "center" }}>
      <div className="card-title">{label}</div>
      {pairId && (
        <div style={{ fontSize: 11, color: "#9ca3af", marginBottom: 4 }}>
          {pairId}
        </div>
      )}
      <div className="metric-value" style={{ color, fontSize: 32 }}>
        {value >= 0 ? "+" : ""}
        {value.toFixed(3)}
      </div>
      <div style={{ position: "relative", marginTop: 12 }}>
        <div className="gauge-bar">
          <div
            className="gauge-fill"
            style={{
              width: `${pct}%`,
              background: color,
            }}
          />
        </div>
        {/* Center line */}
        <div
          style={{
            position: "absolute",
            top: -2,
            left: `${midPct}%`,
            width: 1,
            height: 12,
            background: "#4b5563",
          }}
        />
        {/* Entry threshold markers */}
        <div
          style={{
            position: "absolute",
            top: -2,
            left: `${((entryThreshold - min) / range) * 100}%`,
            width: 1,
            height: 12,
            background: "#22c55e40",
          }}
        />
        <div
          style={{
            position: "absolute",
            top: -2,
            left: `${((-entryThreshold - min) / range) * 100}%`,
            width: 1,
            height: 12,
            background: "#ef444440",
          }}
        />
      </div>
      <div className="metric-sub">
        Entry: +/-{entryThreshold.toFixed(1)} | Exit: +/-{exitThreshold.toFixed(1)}
      </div>
    </div>
  );
}
