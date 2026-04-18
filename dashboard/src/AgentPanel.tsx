import { useEffect, useState } from "react";

type Health = { status: string; service: string };

export default function AgentPanel() {
  const [health, setHealth] = useState<Health | null>(null);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => setHealth({ status: "offline", service: "nexus" }));
  }, []);

  return (
    <section>
      <h2>API / agent plane</h2>
      <pre style={{ background: "#0f172a", color: "#e2e8f0", padding: 16, borderRadius: 8 }}>
        {JSON.stringify(health, null, 2)}
      </pre>
    </section>
  );
}
