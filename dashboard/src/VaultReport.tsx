export default function VaultReport() {
  return (
    <section>
      <h2>Vault LP snapshot</h2>
      <p style={{ color: "#64748b" }}>
        Wire to `/api/tools/call` with `get_performance` and vault sub-account marks. Placeholder metrics below.
      </p>
      <ul>
        <li>30d Sharpe: —</li>
        <li>Max drawdown: —</li>
        <li>Strategy mix: stat-arb / MM / carry</li>
      </ul>
    </section>
  );
}
