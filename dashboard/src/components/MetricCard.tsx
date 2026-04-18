interface MetricCardProps {
  label: string;
  value: string | number;
  sub?: string;
  color?: "positive" | "negative" | "neutral" | "accent";
}

const COLOR_MAP = {
  positive: "#22c55e",
  negative: "#ef4444",
  neutral: "#e5e5e5",
  accent: "#a78bfa",
};

export default function MetricCard({ label, value, sub, color = "neutral" }: MetricCardProps) {
  return (
    <div className="card">
      <div className="card-title">{label}</div>
      <div className="metric-value" style={{ color: COLOR_MAP[color] }}>
        {value}
      </div>
      {sub && <div className="metric-sub">{sub}</div>}
    </div>
  );
}
