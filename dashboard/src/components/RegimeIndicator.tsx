interface Props {
  regime: string;
  confidence?: number;
}

const REGIME_CONFIG: Record<string, { label: string; color: string; desc: string }> = {
  mean_reverting: { label: "MEAN REV", color: "#22c55e", desc: "Normal operation" },
  trending: { label: "TRENDING", color: "#eab308", desc: "Widened thresholds" },
  chaotic: { label: "CHAOTIC", color: "#ef4444", desc: "Trading halted" },
  transitioning: { label: "TRANSIT", color: "#f97316", desc: "Reduced activity" },
  unknown: { label: "UNKNOWN", color: "#6b7280", desc: "Detecting..." },
};

export default function RegimeIndicator({ regime, confidence }: Props) {
  const config = REGIME_CONFIG[regime] || REGIME_CONFIG.unknown;

  return (
    <div className="card" style={{ textAlign: "center" }}>
      <div className="card-title">Market Regime</div>
      <div
        className={`regime-badge ${regime}`}
        style={{ fontSize: 16, padding: "8px 20px", marginTop: 8 }}
      >
        {config.label}
      </div>
      <div style={{ fontSize: 12, color: config.color, marginTop: 8 }}>
        {config.desc}
      </div>
      {confidence !== undefined && (
        <div className="metric-sub">Confidence: {(confidence * 100).toFixed(1)}%</div>
      )}
    </div>
  );
}
