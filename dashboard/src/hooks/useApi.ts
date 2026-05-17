import { useState, useEffect, useCallback, useRef } from "react";

const API_BASE = import.meta.env.VITE_API_URL || "";

async function fetchJSON<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

/** Poll an API endpoint at a fixed interval. */
export function usePolling<T>(
  path: string,
  intervalMs: number = 5000,
) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const mountedRef = useRef(true);

  const refresh = useCallback(async () => {
    try {
      const result = await fetchJSON<T>(path);
      if (mountedRef.current) {
        setData(result);
        setError(null);
      }
    } catch (e: any) {
      if (mountedRef.current) setError(e.message);
    } finally {
      if (mountedRef.current) setLoading(false);
    }
  }, [path]);

  useEffect(() => {
    mountedRef.current = true;
    refresh();
    const id = setInterval(refresh, intervalMs);
    return () => {
      mountedRef.current = false;
      clearInterval(id);
    };
  }, [refresh, intervalMs]);

  return { data, error, loading, refresh };
}

// ── Typed hooks ──────────────────────────────────────────────────────────────

export interface StatusData {
  system_running: boolean;
  trading_paused: boolean;
  circuit_breaker_active: boolean;
  circuit_breaker_reason: string;
  current_regime: string;
  open_pairs: number;
  equity_usd: number;
  pnl_usd_day: number;
  pnl_usd_total: number;
  drawdown_pct: number;
  agent_run_count: number;
  llm_cost_today_usd: number;
  win_rate: number;
}

export function useStatus(interval = 5000) {
  return usePolling<StatusData>("/status", interval);
}

export interface PnLData {
  daily_pnl: number;
  total_pnl: number;
  equity: number;
  equity_peak: number;
  drawdown_pct: number;
  win_rate: number;
  total_trades: number;
  total_wins: number;
  total_commission: number;
}

export function usePnL(interval = 10000) {
  return usePolling<PnLData>("/pnl", interval);
}

export interface PositionsData {
  positions: any[];
  open_pairs: number;
}

export function usePositions(interval = 5000) {
  return usePolling<PositionsData>("/positions", interval);
}

export interface SpreadState {
  pair_id: string;
  z_score: number;
  spread_value: number;
  hedge_ratio: number;
  price_a: number;
  price_b: number;
  is_active_trade: boolean;
}

export function useSpreads(interval = 3000) {
  return usePolling<{ spread_states: Record<string, SpreadState> }>("/pairs", interval);
}

export interface AgentData {
  agent_run_count: number;
  last_agent_run_ts: number;
  current_regime: string;
  regime_confidence: number;
  llm_calls_today: number;
  llm_cost_today: number;
}

export function useAgents(interval = 10000) {
  return usePolling<AgentData>("/agents/status", interval);
}

export interface RiskData {
  circuit_breaker_active: boolean;
  circuit_breaker_reason: string;
  daily_loss_halt: boolean;
  drawdown_pct: number;
  daily_pnl_pct: number;
}

export function useRisk(interval = 5000) {
  return usePolling<RiskData>("/risk", interval);
}

export interface EquityCurveData {
  equity_curve: { time: number; value: number }[];
  current_equity: number;
}

export function useEquityCurve(interval = 10000) {
  return usePolling<EquityCurveData>("/equity-curve", interval);
}

// ── Actions ──────────────────────────────────────────────────────────────────

export async function togglePause(paused: boolean): Promise<void> {
  await fetch(`${API_BASE}/pause`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paused }),
  });
}

export async function emergencyHalt(reason: string): Promise<void> {
  await fetch(`${API_BASE}/halt`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reason }),
  });
}

export async function resetCircuitBreaker(): Promise<void> {
  await fetch(`${API_BASE}/reset-circuit-breaker`, { method: "POST" });
}
