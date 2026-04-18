interface Position {
  pair_id: string;
  direction: string;
  entry_z: number;
  current_z: number;
  pnl_usd: number;
  size_usd: number;
  entry_ts: number;
  regime: string;
}

interface Props {
  positions: Position[];
  openPairs: number;
}

export default function PositionsTable({ positions, openPairs }: Props) {
  const formatAge = (ts: number) => {
    const hours = (Date.now() / 1000 - ts) / 3600;
    if (hours < 1) return `${Math.round(hours * 60)}m`;
    if (hours < 24) return `${hours.toFixed(1)}h`;
    return `${(hours / 24).toFixed(1)}d`;
  };

  return (
    <div className="card">
      <div className="card-title">Open Positions ({openPairs})</div>
      {positions.length === 0 ? (
        <div style={{ color: "#6b7280", padding: "20px 0", textAlign: "center" }}>
          No open positions
        </div>
      ) : (
        <table className="table">
          <thead>
            <tr>
              <th>Pair</th>
              <th>Dir</th>
              <th>Entry Z</th>
              <th>Cur Z</th>
              <th>P&L</th>
              <th>Size</th>
              <th>Age</th>
              <th>Regime</th>
            </tr>
          </thead>
          <tbody>
            {positions.map((p) => (
              <tr key={p.pair_id}>
                <td style={{ fontWeight: 600 }}>{p.pair_id}</td>
                <td>{p.direction === "long_spread" ? "LONG" : "SHORT"}</td>
                <td>{p.entry_z.toFixed(3)}</td>
                <td
                  style={{
                    color:
                      Math.abs(p.current_z) > 2 ? "#ef4444" : "#e5e5e5",
                  }}
                >
                  {p.current_z.toFixed(3)}
                </td>
                <td
                  style={{
                    color: p.pnl_usd >= 0 ? "#22c55e" : "#ef4444",
                    fontWeight: 600,
                  }}
                >
                  ${p.pnl_usd >= 0 ? "+" : ""}
                  {p.pnl_usd.toFixed(2)}
                </td>
                <td>${p.size_usd.toFixed(0)}</td>
                <td>{formatAge(p.entry_ts)}</td>
                <td>
                  <span className={`regime-badge ${p.regime}`}>
                    {p.regime}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
