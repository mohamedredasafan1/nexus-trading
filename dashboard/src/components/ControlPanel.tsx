import { togglePause, emergencyHalt, resetCircuitBreaker } from "../hooks/useApi";
import { useState } from "react";

interface Props {
  paused: boolean;
  circuitBreakerActive: boolean;
  circuitBreakerReason: string;
  onRefresh: () => void;
}

export default function ControlPanel({
  paused,
  circuitBreakerActive,
  circuitBreakerReason,
  onRefresh,
}: Props) {
  const [confirming, setConfirming] = useState<string | null>(null);

  const handlePause = async () => {
    await togglePause(!paused);
    onRefresh();
  };

  const handleHalt = async () => {
    if (confirming !== "halt") {
      setConfirming("halt");
      return;
    }
    await emergencyHalt("dashboard_emergency");
    setConfirming(null);
    onRefresh();
  };

  const handleResetCB = async () => {
    await resetCircuitBreaker();
    onRefresh();
  };

  return (
    <div className="card">
      <div className="card-title">Trading Control</div>
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginTop: 8 }}>
        <button
          className={`btn ${paused ? "btn-success" : ""}`}
          onClick={handlePause}
        >
          {paused ? "Resume Trading" : "Pause Trading"}
        </button>

        <button
          className="btn btn-danger"
          onClick={handleHalt}
        >
          {confirming === "halt" ? "Confirm HALT" : "Emergency Halt"}
        </button>

        {circuitBreakerActive && (
          <button className="btn" onClick={handleResetCB}>
            Reset Circuit Breaker
          </button>
        )}
      </div>

      {circuitBreakerActive && (
        <div className="alert-banner danger" style={{ marginTop: 12 }}>
          CIRCUIT BREAKER ACTIVE: {circuitBreakerReason}
        </div>
      )}

      {paused && !circuitBreakerActive && (
        <div className="alert-banner warning" style={{ marginTop: 12 }}>
          Trading is paused
        </div>
      )}
    </div>
  );
}
